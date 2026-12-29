"""테일러 규칙 금리와 실제 정책금리의 격차(표시 전용, docs/AI_PROFITABILITY.md 2026-12-26).

규칙 금리 = r* + π + 0.5(π − 2) − w × (실업률 − 자연실업률). π는 근원 PCE 전년비(또는 절사평균 PCE), 자연실업률은 CBO NROU, w = 1(테일러 1993을 실업률 격차로 옮김) 또는 2(균형 접근).
r*는 기본 1.0%(과거 점검과 같은 값). 장기 점도표(중립 명목금리) − 2%p도 함께 본다. 실제 금리는 목표 범위 상단 − 0.125(중간값).
규칙은 하나의 기준선일 뿐 연준이 따르는 공식이 아니며 π·r*·자연실업률에 따라 크게 달라진다."""
import numpy as np
import pandas as pd

from src.data import PARQUET

# 과거 점검(실제 표본 2000-08~2026-12. 근원 PCE·실업률은 발표 당시 값, 자연실업률은 2011-02 전 당시 값이 없어 이후 추정치. 정책금리는 6개월 안 0.2%p 이상 변화 기준) 고정값. 2026-12-26 계산.
BACKTEST = {
    "hike_gap1": {"on_pct": 29, "blocks": 5, "hike_on": 62, "hike_off": 16, "lift": 4.0, "hike_on_gap2": 80, "hike_off_gap2": 25, "cut_on": 12,
                  "by_period": (("2000~2009", 101, 0, 2268, 28), ("2010~2019", 1082, 66, 1434, 3), ("2020~", 770, 66, 859, 3))},
    "easy_gap-1": {"hike_on": 9, "hike_off": 37, "cut_on": 28, "blocks": 7},
}


def _v(sid):
    f = PARQUET / f"fredv_{sid}.parquet"
    if not f.exists():
        return pd.Series(dtype=float)
    d = pd.read_parquet(f).sort_values("available_at").drop_duplicates("date", keep="last")
    return d.set_index("date")["value"].sort_index()


def _f(sid):
    f = PARQUET / f"fred_{sid}.parquet"
    return pd.read_parquet(f)["value"].dropna().sort_index() if f.exists() else pd.Series(dtype=float)


def inputs() -> dict:
    p = _v("PCEPILFE").asfreq("MS")
    pi_core = float((p.iloc[-1] / p.iloc[-13] - 1) * 100) if len(p) > 13 else np.nan
    tm = _v("PCETRIM12M159SFRBDAL")
    u, ns = _v("UNRATE"), _v("NROU")
    up = _f("DFEDTARU")
    lr = _v("FEDTARMDLR")
    return {"pi_core": pi_core, "pi_core_month": p.index[-1] if len(p) else None, "pi_trim": float(tm.iloc[-1]) if len(tm) else np.nan,
            "u": float(u.iloc[-1]) if len(u) else np.nan, "u_month": u.index[-1] if len(u) else None,
            "ustar": float(ns.loc[:u.index[-1]].iloc[-1]) if len(ns) and len(u) else np.nan,
            "actual_mid": float(up.iloc[-1] - 0.125) if len(up) else np.nan, "actual_upper": float(up.iloc[-1]) if len(up) else np.nan,
            "lr_neutral": float(lr.iloc[-1]) if len(lr) else np.nan}


def rule(rstar, pi, u, ustar, w):
    return rstar + pi + 0.5 * (pi - 2.0) - w * (u - ustar)


def table() -> pd.DataFrame:
    i = inputs()
    rows = []
    for pi_nm, pi in (("근원 PCE 전년비", i["pi_core"]), ("절사평균 PCE 12개월", i["pi_trim"])):
        for rs_nm, rs in (("r*=1.0%(과거 점검과 같음)", 1.0), (f"r*={i['lr_neutral'] - 2:.1f}%(장기 점도표 − 2)", i["lr_neutral"] - 2.0)):
            for w_nm, w in (("테일러", 1.0), ("균형 접근", 2.0)):
                if np.isnan(pi) or np.isnan(rs):
                    continue
                r = rule(rs, pi, i["u"], i["ustar"], w)
                rows.append({"물가 지표": pi_nm, "r*": rs_nm, "규칙": w_nm, "규칙 금리(%)": r, "실제 중간값(%)": i["actual_mid"], "격차(%p)": r - i["actual_mid"]})
    return pd.DataFrame(rows)


def history(start="2000-01-01") -> pd.DataFrame:
    """차트용: 최신 자료로 계산한 월별 테일러(r*=1.0) 규칙 금리와 실제 중간값. 발표 당시 값이 아니라 현재 개정치라 약간 다르다."""
    p = _v("PCEPILFE").asfreq("MS")
    pi = (p.pct_change(12, fill_method=None) * 100).dropna()
    u = _v("UNRATE").asfreq("MS")
    ns = _v("NROU")
    ns_m = ns.resample("MS").ffill().reindex(u.index).ffill()
    old, up = _f("DFEDTAR"), _f("DFEDTARU")
    tgt = pd.concat([old[old.index < up.index.min()], up - 0.125]) if len(up) else old
    tgt = tgt[~tgt.index.duplicated(keep="last")].resample("MS").last().reindex(pi.index, method="ffill")
    df = pd.DataFrame({"pi": pi, "u": u.reindex(pi.index), "ustar": ns_m.reindex(pi.index), "actual": tgt}).dropna()
    df["taylor"] = rule(1.0, df.pi, df.u, df.ustar, 1.0)
    df["balanced"] = rule(1.0, df.pi, df.u, df.ustar, 2.0)
    return df.loc[start:]
