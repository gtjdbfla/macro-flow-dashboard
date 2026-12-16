import pandas as pd

from src.ai import fedpath


def _write(tmp, name, s, vintage=False):
    if vintage:
        pd.DataFrame({"date": s.index, "available_at": s.index, "value": s.values}).to_parquet(tmp / f"fredv_{name}.parquet")
    else:
        pd.DataFrame({"value": s}).rename_axis("date").to_parquet(tmp / f"fred_{name}.parquet")


def test_conditions_and_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(fedpath, "PARQUET", tmp_path)
    m = pd.date_range("2026-01-01", periods=6, freq="MS")
    _write(tmp_path, "PCEPILFE", pd.Series([100, 100.1, 100.25, 100.5, 100.8, 101.1], m), vintage=True)  # 마지막 3개월 전월비 ≈0.25~0.3
    _write(tmp_path, "PPIFES", pd.Series([100, 100.1, 100.2, 100.3, 100.4, 100.8], m), vintage=True)  # 마지막 +0.4%
    d = pd.date_range("2025-06-01", periods=300, freq="B")
    _write(tmp_path, "BAMLH0A0HYM2", pd.Series([3.0] * 299 + [6.2], d))
    _write(tmp_path, "SAHMREALTIME", pd.Series([0.1] * 299 + [0.6], d))
    _write(tmp_path, "DGS2", pd.Series([4.0] * 300, d))
    _write(tmp_path, "DFEDTARU", pd.Series([4.25] * 300, d))
    _write(tmp_path, "IC4WSA", pd.Series([260000.0] * 300, d))
    c = {x["id"]: x["met"] for x in fedpath.evaluate()}
    assert c["L2"] and c["L3"] and not c["L1"]
    assert c["H2"] and not c["H3"] and not c["H4"]
    assert fedpath.counts(fedpath.evaluate())["인하"] == {"met": 2, "known": 3, "total": 3}


def test_missing_data_is_undetermined(tmp_path, monkeypatch):
    monkeypatch.setattr(fedpath, "PARQUET", tmp_path)
    assert all(x["met"] is None for x in fedpath.evaluate())


def test_market_gap_picks_matching_bucket(tmp_path, monkeypatch):
    monkeypatch.setattr(fedpath, "PARQUET", tmp_path)
    d = pd.date_range("2026-01-01", periods=5, freq="B")
    _write(tmp_path, "DFEDTARU", pd.Series([4.25] * 5, d))
    for two, want in ((4.72, "0.15~0.5%p 높음"), (4.85, "0.5%p 넘게 높음(인상 반영)"), (4.30, "±0.15%p(변화 없음 반영)"), (3.60, "0.5%p 넘게 낮음(인하 반영)")):
        _write(tmp_path, "DGS2", pd.Series([two] * 5, d))
        gap, i, _, _ = fedpath.market_gap()
        assert fedpath.MARKET_TABLE[i][2] == want and abs(gap - (two - 4.25)) < 1e-9
    assert all(a[1] == b[0] for a, b in zip(fedpath.MARKET_TABLE, fedpath.MARKET_TABLE[1:]))  # 구간이 빈틈 없이 이어짐
