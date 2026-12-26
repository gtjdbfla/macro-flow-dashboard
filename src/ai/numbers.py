"""AI 투자를 숫자로: 누가 얼마를 쓰고(빅테크·Oracle·CoreWeave CAPEX), 공급사가 얼마를 벌고(NVIDIA·Micron), 클라우드가 얼마를 파는지(AWS·Google Cloud),
얼마가 계약돼 있는지(수주잔고) 분기별로 나열한다. 판정은 하지 않는다. 금액 단위 억 달러, 회사 전체 재무라 AI 전용 금액이 아니다.

회계 분기가 회사마다 달라(Oracle 2월·5월·8월·11월 말, NVIDIA 1월·4월·7월·10월 말, Micron 9월 초 등) 분기 '중간 시점'이 속한 달력 분기로 맞춘다."""
import numpy as np
import pandas as pd

from src.ai import metrics as M
from src.data import PARQUET

BIG4 = ["MSFT", "GOOGL", "AMZN", "META"]


def _cal_q(end):
    mid = pd.Timestamp(end) - pd.Timedelta(days=45)
    return pd.Period(mid, freq="Q")


def _q(d, ticker, metric, months=None):
    v, _ = M.wide(d, ticker)
    if metric not in v:
        return pd.Series(dtype=float)
    s = v[metric].dropna()
    if months is not None:  # 결산월이 아닌 이상한 기준일(예: Meta 10-31)을 거른다
        s = s[s.index.month.isin(months)]
    s.index = [_cal_q(i) for i in s.index]
    return s[~s.index.duplicated(keep="last")]


def quarterly(n=6, d=None) -> pd.DataFrame:
    d = M.load() if d is None else d
    rows = {}
    capex = {t: _q(d, t, "capex") for t in BIG4 + ["ORCL", "CRWV"]}
    big4 = pd.concat([capex[t] for t in BIG4], axis=1).dropna().sum(axis=1)
    infra = pd.concat([capex["ORCL"], capex["CRWV"]], axis=1).dropna().sum(axis=1)
    ocf = pd.concat([_q(d, t, "ocf") for t in BIG4], axis=1).dropna().sum(axis=1)
    yoy = lambda s: (s / s.shift(4) - 1) * 100  # noqa: E731  분기 인덱스가 연속일 때만 의미
    def cont(s):
        s = s.sort_index()
        return s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="Q"))
    big4, infra, ocf = cont(big4), cont(infra), cont(ocf)
    rows["빅테크 4사 CAPEX"] = big4 / 1e8
    rows["  빅테크 전년 대비 %"] = yoy(big4)
    for t, nm in (("MSFT", "Microsoft"), ("GOOGL", "Alphabet"), ("AMZN", "Amazon"), ("META", "Meta")):
        rows[f"  {nm}"] = cont(capex[t]) / 1e8
    rows["Oracle·CoreWeave CAPEX"] = infra / 1e8
    rows["6사 CAPEX 합계"] = (big4 + infra) / 1e8
    for t, nm, mo in (("META", "Meta", (3, 6, 9, 12)), ("ORCL", "Oracle", (2, 5, 8, 11))):
        u = _q(d, t, "unrec_oblig", months=mo)
        if len(u):
            rows[f"  {nm} 미기록 약정(공시 태그)"] = cont(u) / 1e8
    rows["빅테크 4사 영업현금흐름"] = ocf / 1e8
    rows["빅테크 4사 잉여현금흐름"] = (ocf - big4) / 1e8
    da = cont(pd.concat([_q(d, t, "da") for t in BIG4], axis=1).dropna().sum(axis=1))
    rows["빅테크 4사 감가상각"] = da / 1e8
    rows["  감가상각 전년 대비 %"] = yoy(da)
    for t, nm in (("NVDA", "NVIDIA 매출"), ("MU", "Micron 매출")):
        s = cont(_q(d, t, "revenue"))
        rows[nm] = s / 1e8
        rows[f"  {nm.split()[0]} 전년 대비 %"] = yoy(s)
    cs = pd.read_parquet(PARQUET / "cloud_segments.parquet") if (PARQUET / "cloud_segments.parquet").exists() else pd.DataFrame()
    for t, nm in (("AMZN", "AWS 매출"), ("GOOGL", "Google Cloud 매출")):
        x = cs[cs.ticker == t].dropna(subset=["cloud_rev"]) if len(cs) else pd.DataFrame()
        if len(x):
            s = pd.Series(x.cloud_rev.values * 1e6, index=[pd.Period(e, freq="Q") for e in x.quarter_end])
            s = cont(s[~s.index.duplicated(keep="last")])
            rows[nm] = s / 1e8
            rows[f"  {nm.replace(' 매출', '')} 전년 대비 %"] = pd.Series(x.cloud_rev.values / x.cloud_rev_prior.values * 100 - 100,
                                                                                     index=[pd.Period(e, freq="Q") for e in x.quarter_end]).groupby(level=0).last()
    rpo = pd.concat([_q(d, t, "rpo") for t in ("MSFT", "GOOGL", "ORCL", "CRWV")], axis=1).dropna().sum(axis=1)
    rows["수주잔고(MSFT·GOOGL·ORCL·CRWV)"] = cont(rpo) / 1e8 if len(rpo) else pd.Series(dtype=float)
    bea = PARQUET / "fredv_B935RC1Q027SBEA.parquet"
    if bea.exists():
        b = pd.read_parquet(bea).sort_values("available_at").drop_duplicates("date", keep="last").set_index("date")["value"]
        b.index = [pd.Period(i, freq="Q") for i in b.index]
        rows["미국 컴퓨터·주변기기 투자(BEA, 연율)"] = b * 10   # 10억 달러 → 억 달러
    t = pd.DataFrame(rows).T
    cols = sorted(c for c in t.columns if t[c].notna().sum() >= 8)[-n:]
    t = t[cols]
    t.columns = [str(c) for c in cols]
    return t


def annual(d=None) -> pd.DataFrame:
    """달력 연도별 6사 CAPEX(4개 분기가 모두 있는 해만, 올해는 공시된 분기 합)."""
    d = M.load() if d is None else d
    out = {}
    for t in BIG4 + ["ORCL", "CRWV"]:
        s = _q(d, t, "capex")
        out[t] = s.groupby(s.index.year).agg(["sum", "count"])
    years = sorted(set().union(*[set(v.index) for v in out.values()]))
    rows = []
    for y in years[-4:]:
        b = sum(out[t].loc[y, "sum"] for t in BIG4 if y in out[t].index)
        nb = min(out[t].loc[y, "count"] if y in out[t].index else 0 for t in BIG4)
        o = sum(out[t].loc[y, "sum"] for t in ("ORCL", "CRWV") if y in out[t].index)
        rows.append({"연도": int(y), "빅테크 4사": b / 1e8, "Oracle·CoreWeave": o / 1e8, "합계": (b + o) / 1e8, "반영 분기": int(nb)})
    a = pd.DataFrame(rows)
    a["연도"] = a["연도"].astype(str)
    a["빅테크 전년 대비 %"] = (a["빅테크 4사"] / a["빅테크 4사"].shift(1) - 1) * 100
    last = a.iloc[-1]
    if last["반영 분기"] < 4:  # 올해가 덜 끝났으면 작년 같은 분기 수와 비교
        y, k = int(last["연도"]), int(last["반영 분기"])
        prev = sum(_q(d, t, "capex").loc[lambda s: (s.index.year == y - 1) & (s.index.quarter <= k)].sum() for t in BIG4)
        a.loc[a.index[-1], "빅테크 전년 대비 %"] = (last["빅테크 4사"] * 1e8 / prev - 1) * 100 if prev else np.nan
        a.loc[a.index[-1], "연도"] = f"{y}(1~{k}분기)"
    return a


def taiwan_monthly(n=6) -> pd.DataFrame:
    f = PARQUET / "twse_monthly.parquet"
    if not f.exists():
        return pd.DataFrame()
    t = pd.read_parquet(f)
    g = t.groupby("month").agg(rev=("rev", "sum"), prior=("rev_prior_year", "sum"), n=("ticker", "nunique"))
    g = g[g.n == g.n.max()]
    g["전년 대비 %"] = (g.rev / g.prior - 1) * 100
    g["월매출(억 대만달러)"] = g.rev / 1e5   # 천 대만달러 → 억
    return g.tail(n)[["월매출(억 대만달러)", "전년 대비 %", "n"]]


# 실적 발표 직후 10-Q가 SEC에 올라오기 전의 회사 발표치(수기). 10-Q가 들어오면 분기 표가 자동으로 대신하므로 오래된 행은 지운다.
# (회사, 분기, 항목, 값, 출처)
MU_Q1FY27 = "https://investors.micron.com/news/press-release/2026/Micron-Technology-Inc--Reports-Record-Results-for-the-First-Quarter-of-Fiscal-2027/default.aspx"
MU_Q1FY27_REMARKS = "https://s25.q4cdn.com/621799436/files/doc_financials/2027/q1/Q1FY27-Prepared-Remarks.pdf"
RECENT_RELEASES = (
    ("Micron", "회계 1분기(9~11월, 2026-12-03 종료)", "매출", "636억 달러(직전 분기 +17%, 전년 +366%). 가이던스 615억±15억 상회", MU_Q1FY27),
    ("Micron", "회계 1분기", "DRAM / NAND 매출", "DRAM 465억(73%, 직전 +17%) · NAND 166억(26%, +18%)", MU_Q1FY27_REMARKS),
    ("Micron", "회계 1분기", "가격", "DRAM 평균가 약 +10%(직전 분기 대비), NAND 20%대 초반 상승. 출하량 DRAM 한 자릿수 중반 증가, NAND 소폭 감소", MU_Q1FY27_REMARKS),
    ("Micron", "회계 1분기", "마진·현금", "매출총이익률 87.0%(비GAAP), 영업이익률 82.9%(GAAP). 영업현금흐름 482억, 순CAPEX 117억, 재고일수 115일(−14일)", MU_Q1FY27),
    ("Micron", "회계 1분기", "장기 계약", "장기 공급계약 29건(직전 19건). 계약 잔고(RPO) 약 1,720억, 고객이 낸 보증금 등 누적 410억", MU_Q1FY27_REMARKS),
    ("Micron", "회계 2분기 가이던스", "매출·마진", "매출 680억±15억, 매출총이익률 약 87%. 상반기 CAPEX 약 240억(기존 예상보다 낮음), 하반기는 더 높음", MU_Q1FY27_REMARKS),
    ("Micron", "전망(회사 견해)", "수급", "HBM 2027년 물량 가격·수량 확정 완판. 업계 HBM 시장 2027년 약 3배(2,000억 달러 근접). DRAM 수급은 2027·2028년이 2026년보다 더 빡빡. "
     "다만 수출 허가·데이터센터 규제와 자금 조달·소비자 수요 약세가 수요 전망에 영향(특히 NAND 단기)", MU_Q1FY27_REMARKS),
)
