"""연준 정책금리 사이클: 지금 어느 국면인가, 과거 사이클은 얼마나 이어졌나(표시 전용, docs/AI_PROFITABILITY.md 2026-12-17).

정책금리는 2008-12-15까지 목표금리(DFEDTAR), 이후 목표 범위 상단(DFEDTARU). 같은 방향의 연속된 변경을 한 사이클로 묶는다.
국면 이름은 마지막 변경의 방향과 그 뒤 지난 기간으로 정한다(4개월 넘게 움직이지 않으면 '동결'). 언제 바뀔지는 예측하지 않고,
과거 사이클의 길이를 참고로 보여 준다."""
import numpy as np
import pandas as pd

from src.data import PARQUET

HOLD_MONTHS = 4      # 마지막 변경 뒤 이 기간이 지나면 '동결'로 부른다(FOMC는 연 8회, 두 번 넘게 쉬면 동결)
SINCE = "1989-06-01"  # 1989년 초까지 이어진 인상 사이클은 시작이 표본 밖이라 제외(1989-06 인하부터)


def _fred(sid):
    f = PARQUET / f"fred_{sid}.parquet"
    return pd.read_parquet(f)["value"].dropna().sort_index() if f.exists() else pd.Series(dtype=float)


def policy_rate() -> pd.Series:
    old, up = _fred("DFEDTAR"), _fred("DFEDTARU")
    if up.empty:
        return old
    s = pd.concat([old[old.index < up.index.min()], up]).sort_index()
    return s[~s.index.duplicated(keep="last")]


def moves(rate: pd.Series) -> pd.Series:
    d = rate.diff()
    return d[d.abs() >= 0.1].loc[SINCE:]


def cycles(rate: pd.Series) -> pd.DataFrame:
    """같은 방향 변경을 묶은 사이클 표. 다음 사이클의 첫 변경까지 쉰 기간(개월)을 함께."""
    mv = moves(rate)
    rows, cur = [], None
    for d, v in mv.items():
        sgn = int(np.sign(v))
        if cur is None or sgn != cur["dir"]:
            if cur is not None:
                rows.append(cur)
            cur = {"dir": sgn, "first": d, "last": d, "n": 1, "bp": round(v * 100), "start_rate": float(rate.loc[:d].iloc[-2]) if len(rate.loc[:d]) > 1 else np.nan,
                   "end_rate": float(rate.loc[d])}
        else:
            cur.update(last=d, n=cur["n"] + 1, bp=cur["bp"] + round(v * 100), end_rate=float(rate.loc[d]))
    if cur is not None:
        rows.append(cur)
    c = pd.DataFrame(rows)
    if c.empty:
        return c
    c["next_first"] = c["first"].shift(-1)
    c["months"] = ((c["last"] - c["first"]).dt.days / 30.44).round(1)
    c["hold_months"] = ((c["next_first"] - c["last"]).dt.days / 30.44).round(1)
    return c


def current(rate: pd.Series = None, today=None) -> dict:
    rate = policy_rate() if rate is None else rate
    c = cycles(rate)
    if c.empty:
        return {}
    today = pd.Timestamp(today or rate.index[-1])
    last = c.iloc[-1]
    since = (today - last["last"]).days / 30.44
    if last["dir"] > 0:
        phase = "긴축 진행" if since <= HOLD_MONTHS else "고점 동결(긴축 유지)"
    else:
        phase = "완화 진행" if since <= HOLD_MONTHS else "저점 동결(완화 유지)"
    # 과거 같은 방향 사이클이 끝난 뒤 반대 방향 첫 변경까지 걸린 기간(이번 사이클 제외)
    past = c.iloc[:-1]
    same = past[past.dir == last["dir"]].dropna(subset=["hold_months"])
    return {"rate": float(rate.iloc[-1]), "phase": phase, "dir": int(last["dir"]), "first": last["first"], "last": last["last"], "n": int(last["n"]),
            "bp": int(last["bp"]), "months_since_last": round(since, 1), "months_in_cycle": round((today - last["first"]).days / 30.44, 1),
            "past_hold": same[["first", "last", "n", "bp", "months", "hold_months", "end_rate"]], "cycles": c}


def real_rate() -> pd.DataFrame:
    """정책금리 − 근원 PCE 전년비(발표 당시 최신 값, 월말 기준)."""
    f = PARQUET / "fredv_PCEPILFE.parquet"
    if not f.exists():
        return pd.DataFrame()
    v = pd.read_parquet(f).sort_values("available_at").drop_duplicates("date", keep="last").set_index("date")["value"].sort_index().asfreq("MS")
    pce = (v.pct_change(12, fill_method=None) * 100).dropna()
    r = policy_rate().resample("MS").last().reindex(pce.index, method="ffill")
    return pd.DataFrame({"policy": r, "core_pce": pce, "real": r - pce}).dropna()


def summary(today=None) -> dict:
    """화면용 요약: 현재 국면, 과거 같은 방향 사이클 통계, '이번이 마지막 변경이라면' 과거 기준 첫 반대 방향 변경 시기 범위."""
    c = current(today=today)
    if not c:
        return {}
    allc = c["cycles"]
    past_same = allc.iloc[:-1][allc.iloc[:-1].dir == c["dir"]]
    hold = past_same.hold_months.dropna()
    out = dict(c)
    out["past_n"] = len(past_same)
    out["past_months"] = (past_same.months.min(), past_same.months.median(), past_same.months.max())
    out["past_moves"] = (int(past_same.n.min()), int(past_same.n.median()), int(past_same.n.max()))
    out["past_bp"] = (int(past_same.bp.abs().min()), int(past_same.bp.abs().median()), int(past_same.bp.abs().max()))
    if len(hold):
        q = [hold.min(), hold.median(), hold.max()]
        out["hold"] = tuple(q)
        out["if_last"] = tuple((c["last"] + pd.DateOffset(days=int(m * 30.44))) for m in q)
    rr = real_rate()
    if len(rr):
        # 최신 정책금리(월 중간에 올렸다면 그 값)에서 최신 근원 PCE 전년비를 뺀다. 월별 표의 마지막 행은 그 달 말 금리라 인상 직후에는 한 달 늦다.
        now_real = float(c["rate"] - rr.core_pce.iloc[-1])
        out["real"] = now_real
        out["real_asof"] = rr.index[-1]
        out["real_pct"] = float((rr.real.loc["1990":] <= now_real).mean())
        # 과거 같은 방향 사이클이 끝난 달의 실질 정책금리
        out["real_at_end"] = [float(rr.real.loc[:r["last"]].iloc[-1]) for _, r in past_same.iterrows() if len(rr.real.loc[:r["last"]])]
    w = _fred("WALCL")
    if len(w) > 13:
        out["bs_13w"] = float(w.iloc[-1] / w.iloc[-14] - 1)
    return out
