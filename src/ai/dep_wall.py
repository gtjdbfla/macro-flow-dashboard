"""감가상각 벽: 이미 쓴 CAPEX가 앞으로 감가상각으로 얼마나 흘러들어와 이익을 누르나(표시 전용, docs/AI_PROFITABILITY.md 2026-12-25).

회사별로 과거 연간 CAPEX와 감가상각(SEC 10-K, 회계연도 기준)에서 '평균 상각 연수'를 맞추고(직선법, 지출 연도는 절반), 그 구조로 앞으로의 CAPEX 경로에서 감가상각을 계산한다.
금액 단위 십억 달러. MSFT는 6월 결산이라 회계연도와 달력 연도가 반 년 어긋난다. MSFT·GOOGL의 감가상각은 유형자산 감가상각(Depreciation 태그)만이고 무형자산 상각은 빠진다.
적합된 연수가 길게(12~15년) 나오는 것은 CAPEX에 건물·토지가 섞여 있기 때문이며, 서버 비중이 커지면 평균 수명이 짧아져 감가상각이 더 빨리 늘 수 있다(그래서 신규 투자를 6년으로 가정한 값도 같이 본다)."""
import numpy as np
import pandas as pd

from src.ai import metrics as M
from src.ai import numbers as N

CAPEX = {  # 회계연도 연간 현금 CAPEX(10-K, 십억 달러)
    "MSFT": {2013: 4.3, 2014: 5.5, 2015: 5.9, 2016: 8.3, 2017: 8.1, 2018: 11.6, 2019: 13.9, 2020: 15.4, 2021: 20.6, 2022: 23.9, 2023: 28.1, 2024: 44.5, 2025: 64.6},
    "GOOGL": {2013: 7.4, 2014: 11.0, 2015: 9.9, 2016: 10.2, 2017: 13.2, 2018: 25.1, 2019: 23.5, 2020: 22.3, 2021: 24.6, 2022: 31.5, 2023: 32.3, 2024: 52.5, 2025: 91.4},
    "AMZN": {2013: 3.4, 2014: 4.9, 2015: 4.6, 2016: 7.8, 2017: 12.0, 2018: 13.4, 2019: 16.9, 2020: 40.1, 2021: 61.1, 2022: 63.6, 2023: 52.7, 2024: 83.0, 2025: 131.8},
    "META": {2013: 1.4, 2014: 1.8, 2015: 2.5, 2016: 4.5, 2017: 6.7, 2018: 13.9, 2019: 15.1, 2020: 15.1, 2021: 18.6, 2022: 31.4, 2023: 27.3, 2024: 37.3, 2025: 69.7},
}
DEP = {  # 연간 감가상각(10-K, 십억 달러). MSFT·GOOGL은 유형자산 감가상각, AMZN·META는 감가상각·상각 전체
    "MSFT": {2016: 4.9, 2017: 6.1, 2018: 7.7, 2019: 9.7, 2020: 10.7, 2021: 9.3, 2022: 12.6, 2023: 11.0, 2024: 15.2, 2025: 22.0},
    "GOOGL": {2021: 10.3, 2022: 13.5, 2023: 11.9, 2024: 15.3, 2025: 21.1},
    "AMZN": {2016: 6.4, 2017: 11.5, 2018: 15.3, 2019: 21.8, 2020: 25.3, 2021: 34.3, 2022: 41.9, 2023: 48.7, 2024: 52.8, 2025: 65.8},
    "META": {2016: 2.3, 2017: 3.0, 2018: 4.3, 2019: 5.7, 2020: 6.9, 2021: 8.0, 2022: 8.7, 2023: 11.2, 2024: 15.5, 2025: 18.6},
}
NAMES = {"MSFT": "Microsoft", "GOOGL": "Alphabet", "AMZN": "Amazon", "META": "Meta"}
LIVES = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15]


def schedule(capex: pd.Series, life: float, offset=0.0, new_life=None, new_from=2026) -> pd.Series:
    """직선 상각. 지출 연도는 절반, 상각 마지막 해도 절반. new_life가 있으면 new_from 이후 지출에만 적용."""
    out = {}
    ys = sorted(capex.index)
    for y in ys:
        tot = 0.0
        for j in ys:
            age = y - j
            Lj = life if (new_life is None or j < new_from) else new_life
            if age < 0:
                continue
            if age == 0:
                tot += capex[j] / Lj * 0.5
            elif age < Lj:
                tot += capex[j] / Lj
            elif age == Lj:
                tot += capex[j] / Lj * 0.5
        out[y] = tot + offset
    return pd.Series(out)


def fit(ticker: str, first=2016, last=2025):
    """(수명, 오차 RMSE, 오프셋). 오프셋은 모형에 없는 오래된 자산·다른 상각을 상수로 허용."""
    cap = pd.Series(CAPEX[ticker], dtype=float)
    dep = pd.Series(DEP[ticker], dtype=float)
    yrs = [y for y in dep.index if first <= y <= last and y in cap.index]
    best = None
    for L in LIVES:
        m = schedule(cap, L)
        a = float(np.mean(dep.loc[yrs].values - m.loc[yrs].values))
        err = float(np.sqrt(np.mean((m.loc[yrs].values + a - dep.loc[yrs].values) ** 2)))
        if best is None or err < best[1]:
            best = (L, err, a)
    return best


def base_2026(d=None) -> dict:
    """2026년 달력 CAPEX 기준값(십억 달러): 공시된 분기 합 + 남은 분기는 마지막 분기와 같다고 둔다."""
    d = M.load() if d is None else d
    out = {}
    for t in CAPEX:
        c = N._q(d, t, "capex")
        c26 = c[[p for p in c.index if p.year == 2026]]
        out[t] = float((c26.sum() + c26.iloc[-1] * (4 - len(c26))) / 1e9)
    return out


def project(g27, g28, g29, base=None, new_life=None) -> pd.DataFrame:
    """회사별·합계 감가상각(십억 달러), 2025A(모형)~2029E."""
    base = base_2026() if base is None else base
    rows = {}
    for t in CAPEX:
        cap = pd.Series(CAPEX[t], dtype=float)
        cap.loc[2026] = base[t]
        cap.loc[2027] = cap.loc[2026] * (1 + g27)
        cap.loc[2028] = cap.loc[2027] * (1 + g28)
        cap.loc[2029] = cap.loc[2028] * (1 + g29)
        L, _, off = fit(t)
        rows[NAMES[t]] = schedule(cap, L, off, new_life=new_life).loc[2025:2029]
    df = pd.DataFrame(rows)
    df["합계"] = df.sum(axis=1)
    return df


def margin_headwind(dep_total_2025, dep_total_2029, revenue_ttm, rev_growth) -> dict:
    """감가상각 ÷ 매출의 2025 → 2029 변화(%p). 매출 12개월 값을 2026년 수준으로 보고, 감가상각 외 비용은 매출에 비례한다고 가정."""
    r25 = revenue_ttm / (1 + rev_growth)
    r29 = revenue_ttm * (1 + rev_growth) ** 3
    a, b = dep_total_2025 / r25, dep_total_2029 / r29
    return {"2025": a, "2029": b, "change_pp": (b - a) * 100}
