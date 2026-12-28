"""AI 투자를 숫자로: 누가 얼마를 쓰고(빅테크·Oracle·CoreWeave CAPEX), 공급사가 얼마를 벌고(NVIDIA·Micron), 클라우드가 얼마를 파는지(AWS·Google Cloud),
얼마가 계약돼 있는지(수주잔고) 분기별로 나열한다. 판정은 하지 않는다. 금액 단위 억 달러, 회사 전체 재무라 AI 전용 금액이 아니다.

회계 분기가 회사마다 달라(Oracle 2월·5월·8월·11월 말, NVIDIA 1월·4월·7월·10월 말, Micron 9월 초 등) 분기 '중간 시점'이 속한 달력 분기로 맞춘다."""
import numpy as np
import pandas as pd

from src.ai import metrics as M
from src.data import PARQUET

BIG4 = ["MSFT", "GOOGL", "AMZN", "META"]

# 태그가 없어 10-Q 본문에서 손으로 옮긴 장부 밖 약정(억 달러, 달력 분기). 새 10-Q가 나오면 추가한다. 회사마다 범위가 달라 합치지 않는다.
MSFT_LEASES = {"2025Q4": 1551, "2026Q1": 1966, "2026Q2": 3291, "2026Q3": 3646}  # 미개시 리스(주로 데이터센터). 2026Q2는 2차 출처
GOOGL_PURCHASE = {"2026Q1": 2327, "2026Q2": 7070, "2026Q3": 8021}  # SEC XBRL LongTermPurchaseCommitmentAmount. 총 구매 약정(2026Q3 9,244억) 중 다년 계약분
# Amazon 약정표에서 재무상태표 밖 항목: (미개시 리스, 무조건 구매 의무, 유형자산 구매). 유형자산은 2026Q3부터 따로 나왔고 그 전에는 구매 의무에 포함
AMZN_COMMIT = {"2025Q3": (750.21, 729.33, 0), "2026Q2": (1372.14, 1300.65, 0), "2026Q3": (1649.22, 947.59, 1596.40)}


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
    for nm, x in (("Alphabet 다년 구매 약정(수기)", GOOGL_PURCHASE), ("Microsoft 미개시 리스(수기)", MSFT_LEASES), ("Amazon 미개시 리스·구매 약정(수기)", {k: sum(v) for k, v in AMZN_COMMIT.items()})):
        rows[f"  {nm}"] = cont(pd.Series(list(x.values()), index=[pd.Period(k, freq="Q") for k in x], dtype=float))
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


def big4_cash(d=None) -> pd.DataFrame:
    """빅테크 4사 분기 영업현금흐름·CAPEX·잉여현금흐름 합(억 달러). 네 회사가 모두 있는 분기만."""
    d = M.load() if d is None else d
    s = {m: pd.concat([_q(d, t, m) for t in BIG4], axis=1).dropna().sum(axis=1) / 1e8 for m in ("ocf", "capex")}
    t = pd.DataFrame(s).dropna().sort_index()
    return t.assign(fcf=t.ocf - t.capex)


def big4_negative(d=None) -> int:
    """가장 최근 공통 분기에 잉여현금흐름이 적자인 빅테크 수."""
    d = M.load() if d is None else d
    f = pd.concat([_q(d, t, "ocf") - _q(d, t, "capex") for t in BIG4], axis=1).dropna()
    return int((f.iloc[-1] < 0).sum())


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
