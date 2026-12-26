import pandas as pd
import pytest

from src.ai import dep_wall as dw


def test_steady_state_depreciation_equals_capex():
    cap = pd.Series({y: 100.0 for y in range(2000, 2030)})
    s = dw.schedule(cap, 5)
    assert s.loc[2029] == pytest.approx(100.0)            # 일정한 투자가 오래 이어지면 감가상각 = 투자
    assert s.loc[2000] == pytest.approx(10.0)             # 첫 해는 1/5의 절반


def test_new_life_only_affects_new_spending():
    cap = pd.Series({y: 100.0 for y in range(2020, 2030)})
    base, short = dw.schedule(cap, 10), dw.schedule(cap, 10, new_life=5, new_from=2026)
    assert short.loc[2025] == pytest.approx(base.loc[2025]) and short.loc[2029] > base.loc[2029]


def test_fit_recovers_known_life_and_projection_orders_scenarios():
    f = dw.fit("META")
    assert f[0] in dw.LIVES and f[1] < 2.0
    base = {"MSFT": 145.0, "GOOGL": 183.0, "AMZN": 253.0, "META": 117.0}
    flat, up = dw.project(0, 0, 0, base), dw.project(0.45, 0.1, 0, base)
    assert up.loc[2029, "합계"] > flat.loc[2029, "합계"] > flat.loc[2025, "합계"]
    short = dw.project(0, 0, 0, base, new_life=6)
    assert short.loc[2029, "합계"] > flat.loc[2029, "합계"]


def test_margin_headwind_signs():
    h = dw.margin_headwind(130, 400, 1800, 0.19)
    assert h["change_pp"] > 0 and h["2029"] > h["2025"]
