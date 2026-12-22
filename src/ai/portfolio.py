"""보유 종목 위험 계산(표시 전용). 비중은 사용자가 화면에서 넣고 저장하지 않는다. 원화 환산 일간 수익률, 모든 종목이 거래된 공통 구간만 쓴다.
한국·미국 장 시간이 달라 같은 날 상관은 낮게 나오는 경향이 있다(한국 종목은 미국 장이 열리기 전에 마감)."""
import numpy as np
import pandas as pd

# 표시 이름: (px 파일 티커, 통화)
HOLDINGS = {"NVIDIA": ("NVDA", "USD"), "SK하이닉스": ("000660_KS", "KRW"), "KODEX 미국AI광통신": ("0173Y0_KS", "KRW"),
            "AIPO": ("AIPO", "USD"), "Bloom Energy": ("BE", "USD"), "Fermi": ("FRMI", "USD")}


def _close(d):
    return (d["adjclose"] if "adjclose" in d else d["close"]).dropna().sort_index()


def krw_returns(loader) -> pd.DataFrame:
    """loader(티커) -> 가격 DataFrame. 미국 종목은 원/달러 환율을 곱해 원화 수익률로 바꾼다. 공통 거래일만 남긴다."""
    fx = _close(loader("KRW_X"))
    out = {}
    for name, (t, cur) in HOLDINGS.items():
        p = _close(loader(t))
        if cur == "USD":
            p = p * fx.reindex(p.index, method="ffill")
        out[name] = p.pct_change()
    return pd.DataFrame(out).dropna()


def stats(R: pd.DataFrame, w: pd.Series) -> dict:
    w = w.reindex(R.columns).fillna(0.0)
    w = w / w.sum()
    port = R @ w
    cum = (1 + port).cumprod()
    cov = R.cov() * 252
    pv = float(w @ cov @ w)
    rc = (w * (cov @ w)) / pv if pv > 0 else w * 0
    ev = np.linalg.eigvalsh(R.corr().values)[::-1]
    worst = port <= port.quantile(0.05)
    return {"weights": w, "vol": float(np.sqrt(pv)), "maxdd": float((cum / cum.cummax() - 1).min()),
            "worst_day": float(port[worst].mean()), "worst_n": int(worst.sum()), "risk_share": rc,
            "avg_vol": float(w @ (R.std() * np.sqrt(252))), "effective_bets": float(ev.sum() ** 2 / (ev ** 2).sum()),
            "pc1": float(ev[0] / ev.sum()), "span": (R.index[0], R.index[-1], len(R))}


def stress_20d(loader, hy: pd.Series, widen_bp=40, tight_bp=-20) -> pd.DataFrame:
    """하이일드 스프레드가 20거래일 사이 크게 넓어진/좁아진 날들에서 종목별 같은 기간(20거래일) 원화 수익률 평균(겹치는 구간이라 독립 표본은 적음)."""
    fx = _close(loader("KRW_X"))
    rows = []
    for name, (t, cur) in HOLDINGS.items():
        p = _close(loader(t))
        if cur == "USD":
            p = p * fx.reindex(p.index, method="ffill")
        h = hy.reindex(p.index, method="ffill")
        d = pd.DataFrame({"r": p.pct_change(20), "dh": (h - h.shift(20)) * 100}).dropna()
        d = d[d.index >= hy.index[0] + pd.Timedelta(days=30)]
        rows.append({"종목": name, f"하이일드 +{widen_bp}bp↑일 평균 20일 수익률%": round(d[d.dh >= widen_bp].r.mean() * 100, 1) if (d.dh >= widen_bp).sum() >= 5 else np.nan,
                     "해당 일수": int((d.dh >= widen_bp).sum()),
                     f"하이일드 {tight_bp}bp↓일 평균%": round(d[d.dh <= tight_bp].r.mean() * 100, 1) if (d.dh <= tight_bp).sum() >= 5 else np.nan,
                     "일수": int((d.dh <= tight_bp).sum())})
    return pd.DataFrame(rows)


# 장기 스트레스 점검(2026-12-17, 고정값): 원화 환산, 시작→끝 수익률(구간 중 최대 낙폭). 3종목 = NVIDIA·SK하이닉스·Bloom 일간 리밸런싱 동일 비중.
# 광통신·전력은 보유 종목(KODEX·AIPO)의 역사가 짧아 개별 종목 평균(LITE·COHR·CIEN / VRT·ETN·PWR)으로 대신했다.
STRESS_COLS = ("구간", "QQQ", "SOXX", "NVIDIA", "SK하이닉스", "Bloom", "3종목 동일비중", "광통신 대용", "전력 대용")
STRESS_EPISODES = (
    ("2018 4분기 조정(10/1~12/24)", "-22%", "-21%", "-55%", "-18%", "-69%", "-50%", "-22%", "-13%"),
    ("2020년 3월 코로나(2/19~3/23)", "-24%", "-28%", "-29%", "-33%", "-71%", "-45%", "-20%", "-41%"),
    ("2022년 전체(2021-11~2022-12)", "-30%", "-32%", "-54%", "-30%", "-36%", "-35%", "-33%", "-10%"),
    ("2024년 7~8월 엔 캐리", "-14%", "-24%", "-26%", "-35%", "-16%", "-25%", "-20%", "-18%"),
    ("2025년 2~4월 관세", "-20%", "-31%", "-29%", "-22%", "-34%", "-27%", "-36%", "-24%"),
)
# (종목, 고점, 저점, 낙폭, 고점→저점 일수, 회복) — 상장 이후 낙폭 −40% 이상 에피소드(2018년 이후)
DRAWDOWN_HISTORY = (
    ("NVIDIA", "2018-10-03", "2018-12-24", "-56%", 82, "2020-02-12"), ("NVIDIA", "2021-11-29", "2022-10-14", "-60%", 319, "2023-05-17"),
    ("NVIDIA", "2026-05-14", "2026-12-15", "-55%", 215, "미회복(현재 -52%)"),
    ("SK하이닉스", "2021-02-25", "2022-12-29", "-48%", 672, "2024-02-13"), ("SK하이닉스", "2026-06-22", "2026-11-25", "-65%", 156, "미회복(현재 -59%)"),
    ("Bloom", "2018-09-26", "2019-10-24", "-92%", 393, "2021-01-13"), ("Bloom", "2021-02-08", "2024-02-23", "-76%", 1110, "2025-07-28"),
    ("Bloom", "2026-06-22", "2026-11-20", "-64%", 151, "미회복(현재 -51%)"),
)
