import numpy as np
import pandas as pd

from src.ai import borrowers as B


def _d(rows):
    return pd.DataFrame(rows, columns=["ticker", "metric", "end", "value", "filed", "tag"])


def _series(t, metric, vals, ends):
    return [(t, metric, pd.Timestamp(e), v, pd.Timestamp(e) + pd.Timedelta(days=40), "x") for e, v in zip(ends, vals)]


def test_table_runway_and_capex_ratio():
    ends = pd.date_range("2025-09-30", periods=6, freq="QE")
    rows = (_series("IREN", "capex", [1e9] * 6, ends) + _series("IREN", "ocf", [2e8] * 6, ends) + _series("IREN", "revenue", [3e8] * 6, ends)
            + _series("IREN", "debt_nc", [1e9, 1e9, 2e9, 3e9, 4e9, 5e9], ends) + _series("IREN", "cash", [2e9] * 6, ends))
    t = B.table(_d(rows)).iloc[0]
    assert round(t["12개월 CAPEX"]) == 40 and round(t["12개월 영업현금흐름"]) == 8        # 억 달러
    assert abs(t["CAPEX ÷ 영업현금흐름"] - 5.0) < 1e-9
    assert abs(t["현금으로 버티는 기간(년)"] - 20 / 32) < 1e-9                               # 현금 20억 ÷ 부족액 32억
    assert t["차입금 1년 전 대비 %"] > 100


def test_negative_ocf_has_no_ratio_and_runway_is_finite():
    ends = pd.date_range("2025-09-30", periods=5, freq="QE")
    rows = (_series("WULF", "capex", [5e8] * 5, ends) + _series("WULF", "ocf", [-1e7] * 5, ends) + _series("WULF", "cash", [1e9] * 5, ends) + _series("WULF", "debt_nc", [1e9] * 5, ends))
    t = B.table(_d(rows)).iloc[0]
    assert np.isnan(t["CAPEX ÷ 영업현금흐름"]) and np.isfinite(t["현금으로 버티는 기간(년)"])


def test_double_counted_current_debt_is_not_added():
    v = pd.DataFrame({"debt_nc": [9.58e8], "debt_c": [9.58e8]}, index=[pd.Timestamp("2026-09-30")])
    assert B._debt(v) == 9.58e8


def test_ttm_needs_four_consecutive_quarters():
    import numpy as np
    import pandas as pd

    from src.ai.borrowers import _ttm
    q = pd.to_datetime(["2025-08-31", "2025-11-30", "2026-02-28", "2026-05-31", "2026-08-31"])
    v = pd.DataFrame({"revenue": [1, 2, 3, np.nan, 5.0], "capex": [1, 2, 3, 4, 5.0]}, index=q)
    assert np.isnan(_ttm(v, "revenue", q[-1])) and _ttm(v, "capex", q[-1]) == 14
    assert np.isnan(_ttm(v, "없음", q[-1]))
