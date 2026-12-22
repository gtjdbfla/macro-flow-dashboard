import pandas as pd
import pytest

from src.ai import credit as cr


def _curve():
    idx = pd.to_datetime(["2026-10-30", "2026-11-03"])
    return {2: pd.Series([4.0, 4.5], idx), 5: pd.Series([4.2, 4.7], idx), 10: pd.Series([4.6, 5.1], idx)}


def _bonds(**kw):
    row = {"ticker": "ORCL", "filed": pd.Timestamp("2026-11-02"), "currency": "USD", "tenor": 5.0, "ytm": 7.2, "spread_bp": float("nan")}
    row.update(kw)
    return pd.DataFrame([row])


def test_fill_uses_treasury_on_or_before_filing_date():
    d = cr.fill_spread(_bonds(), _curve())
    assert d.spread_bp.iloc[0] == pytest.approx(300)  # 7.2 − 4.2(10/30, 11/3 값은 발행 뒤라 쓰지 않음)
    assert bool(d.spread_est.iloc[0])


def test_fill_interpolates_between_tenors():
    d = cr.fill_spread(_bonds(tenor=7.5, ytm=5.4), _curve())
    assert d.spread_bp.iloc[0] == pytest.approx(100)  # 국채 7.5년 = 4.4


def test_fill_skips_reported_long_foreign_and_negative():
    c = _curve()
    assert cr.fill_spread(_bonds(spread_bp=85.0), c).spread_bp.iloc[0] == 85
    assert not cr.fill_spread(_bonds(spread_bp=85.0), c).spread_est.iloc[0]
    assert pd.isna(cr.fill_spread(_bonds(tenor=20.0), c).spread_bp.iloc[0])
    assert pd.isna(cr.fill_spread(_bonds(currency="EUR"), c).spread_bp.iloc[0])
    assert pd.isna(cr.fill_spread(_bonds(ytm=4.0), c).spread_bp.iloc[0])
