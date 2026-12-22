import numpy as np
import pandas as pd
import pytest

from src.ai import portfolio as pf


def _px(r, start="2026-01-01"):
    idx = pd.bdate_range(start, periods=len(r))
    return pd.DataFrame({"close": 100 * np.cumprod(1 + np.asarray(r)), "adjclose": 100 * np.cumprod(1 + np.asarray(r))}, index=idx)


def _loader(common, n=120):
    rng = np.random.default_rng(1)
    base = rng.normal(0, 0.02, n)
    def f(t):
        if t == "KRW_X":
            return _px(np.zeros(n))
        return _px(common * base + (1 - common) * rng.normal(0, 0.02, n))
    return f


def test_stats_weights_and_risk_shares_sum_to_one():
    R = pf.krw_returns(_loader(0.8))
    s = pf.stats(R, pd.Series({"NVIDIA": 50, "SK하이닉스": 50}))
    assert s["weights"].sum() == pytest.approx(1) and s["risk_share"].sum() == pytest.approx(1)
    assert 1 <= s["effective_bets"] <= 6 and s["maxdd"] <= 0 and s["worst_day"] < 0


def test_correlated_book_has_fewer_independent_bets_and_less_diversification():
    hi = pf.stats(pf.krw_returns(_loader(0.95)), pd.Series(1.0, index=pf.HOLDINGS))
    lo = pf.stats(pf.krw_returns(_loader(0.0)), pd.Series(1.0, index=pf.HOLDINGS))
    assert hi["effective_bets"] < lo["effective_bets"]
    assert hi["avg_vol"] - hi["vol"] < lo["avg_vol"] - lo["vol"]


def test_ai_numbers_quarter_mapping_uses_midpoint():
    from src.ai import numbers as n
    assert str(n._cal_q("2026-11-30")) == "2026Q4"     # Oracle 9~11월 분기
    assert str(n._cal_q("2026-10-25")) == "2026Q3"     # NVIDIA 8~10월 분기
    assert str(n._cal_q("2026-09-30")) == "2026Q3"
