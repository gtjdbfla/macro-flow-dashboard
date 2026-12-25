import pytest

from src.ai import breakeven as be


def test_required_revenue_formula_and_monotonicity():
    # K=1000, 수명 5년, 자본비용 10%, 마진 50% → 1000 × (0.2 + 0.1) ÷ 0.5 = 600
    assert be.required_revenue(1000, 5, 0.10, 0.5) == pytest.approx(600)
    assert be.required_revenue(1000, 8, 0.10, 0.5) < be.required_revenue(1000, 5, 0.10, 0.5)      # 오래 쓰면 필요 매출이 줄어든다
    assert be.required_revenue(1000, 6, 0.10, 0.6) < be.required_revenue(1000, 6, 0.10, 0.4)      # 마진이 높으면 필요 매출이 줄어든다


def test_grid_shape():
    g = be.grid(1000)
    assert g.shape == (3, 3) and g.iloc[0, 0] > g.iloc[-1, -1]
