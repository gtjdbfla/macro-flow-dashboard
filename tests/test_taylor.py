import pandas as pd
import pytest

from scoring import inflation_detail as idt
from scoring import taylor


def test_rule_formula():
    # r*=1, π=3, 실업 격차 −0.4(고용 과열), w=1 → 1 + 3 + 0.5×1 + 0.4 = 4.9
    assert taylor.rule(1.0, 3.0, 4.0, 4.4, 1.0) == pytest.approx(4.9)
    assert taylor.rule(1.0, 2.0, 4.4, 4.4, 2.0) == pytest.approx(3.0)      # 목표 물가·완전고용이면 r* + 2


def test_table_uses_midpoint_and_both_inflation_gauges(tmp_path, monkeypatch):
    monkeypatch.setattr(taylor, "PARQUET", tmp_path)
    m = pd.date_range("2025-01-01", periods=14, freq="MS")
    pce = pd.Series([100 * (1.003 ** i) for i in range(14)], m)
    pd.DataFrame({"date": m, "available_at": m, "value": pce.values}).to_parquet(tmp_path / "fredv_PCEPILFE.parquet")
    for sid, v in (("UNRATE", 4.0), ("NROU", 4.4), ("PCETRIM12M159SFRBDAL", 2.4), ("FEDTARMDLR", 3.4)):
        pd.DataFrame({"date": [m[-1]], "available_at": [m[-1]], "value": [v]}).to_parquet(tmp_path / f"fredv_{sid}.parquet")
    pd.DataFrame({"value": [4.25]}, index=pd.to_datetime(["2026-02-01"])).rename_axis("date").to_parquet(tmp_path / "fred_DFEDTARU.parquet")
    t = taylor.table()
    assert len(t) == 8 and set(t["물가 지표"]) == {"근원 PCE 전년비", "절사평균 PCE 12개월"}
    assert t["실제 중간값(%)"].iloc[0] == pytest.approx(4.125)
    core = t[t["물가 지표"].str.startswith("근원")]["규칙 금리(%)"].min()
    trim = t[t["물가 지표"].str.startswith("절사")]["규칙 금리(%)"].max()
    assert core > trim                                                      # 물가가 높은 지표일수록 규칙 금리가 높다


def test_annualised_rate():
    s = pd.Series([100.0, 100.0, 100.0, 101.0])
    assert idt.ann(s, 3) == pytest.approx(((101 / 100) ** 4 - 1) * 100)
