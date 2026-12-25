import pandas as pd

from scoring import fed_dots as fd


def _vint(rows):
    return pd.DataFrame(rows, columns=["date", "value", "available_at"]).astype({"date": "datetime64[ns]", "available_at": "datetime64[ns]"})


def test_dots_forward_fill_between_changes_and_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(fd, "PARQUET", tmp_path)
    v = _vint([("2026-01-01", 3.4, "2026-03-18"), ("2027-01-01", 3.1, "2026-03-18"), ("2028-01-01", 3.1, "2026-03-18"),
               ("2027-01-01", 4.6, "2026-12-09"), ("2028-01-01", 4.1, "2026-12-09"), ("2029-01-01", 3.6, "2026-12-09"), ("2026-01-01", 4.1, "2026-09-16")])
    v.to_parquet(tmp_path / "fredv_FEDTARMD.parquet")
    lr = _vint([("2026-03-18", 3.1, "2026-03-18"), ("2026-12-09", 3.4, "2026-12-09")])
    lr.to_parquet(tmp_path / "fredv_FEDTARMDLR.parquet")
    pd.DataFrame({"value": [4.85]}, index=pd.to_datetime(["2026-12-24"])).rename_axis("date").to_parquet(tmp_path / "fred_DGS2.parquet")
    pd.DataFrame({"value": [4.25]}, index=pd.to_datetime(["2026-12-10"])).rename_axis("date").to_parquet(tmp_path / "fred_DFEDTARU.parquet")
    d = fd.dots()
    assert d.loc["2026-12-09", 2026] == 4.1 and d.loc["2026-12-09", 2027] == 4.6 and d.loc["2026-03-18", 2027] == 3.1   # 값이 안 바뀐 연도는 이전 회의 값으로 이어 채움
    s = fd.summary()
    assert s["peak_year"] == 2027 and abs(s["peak"] - 4.725) < 1e-9 and s["cut_year"] == 2028
    assert abs(s["dots_avg_2y"] - (4.725 + 4.225) / 2) < 1e-9 and s["lr_prev"] == 3.1


def test_decomposition_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(fd, "PARQUET", tmp_path)
    idx = pd.to_datetime(["2026-12-17", "2026-12-18"])
    for sid, v in (("DGS10", [4.99, 4.98]), ("THREEFYTP10", [0.87, 0.88]), ("DFII10", [2.86, 2.84]), ("T10YIE", [2.13, 2.14]), ("T5YIFR", [2.15, 2.15])):
        pd.DataFrame({"value": v}, index=idx).rename_axis("date").to_parquet(tmp_path / f"fred_{sid}.parquet")
    x = fd.decompose_10y()
    assert abs(x.expected_path.iloc[-1] + x.tp.iloc[-1] - x.y10.iloc[-1]) < 1e-9
