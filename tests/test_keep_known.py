import pandas as pd

from src.data import keep_known


def _d(**k):
    return pd.DataFrame({"close": list(k.values())}, index=pd.to_datetime([f"2026-12-{x[1:]}" for x in k]))


def test_missing_last_day_is_restored():
    r = keep_known(_d(d23=100.0, d24=101.0), _d(d23=100.0, d24=101.0, d28=99.0))
    assert list(r.close) == [100, 101, 99]


def test_gap_is_filled_but_new_values_win():
    r = keep_known(_d(d24=101.5, d29=103.0), _d(d24=101.0, d28=99.0))
    assert list(r.close) == [101.5, 99, 103]


def test_split_or_first_download_uses_new_only():
    new = _d(d23=10.0, d24=10.1)
    assert keep_known(new, _d(d23=100.0, d24=101.0, d28=99.0)).equals(new) and keep_known(new, None).equals(new)
    assert len(keep_known(_d(d24=1.0), _d(d1=1.0, d24=1.0))) == 1  # 오래된 날짜는 건드리지 않는다


def test_prefer_total_revenue_only_when_larger_or_missing():
    from src.data import prefer_total
    got = {1: (200.0, "a", "계약"), 2: (184.7, "a", "계약")}
    r = prefer_total(got, {1: (228.0, "b", "Revenues"), 2: (184.8, "b", "Revenues"), 3: (50.0, "b", "Revenues")})
    assert r[1][0] == 228 and r[2][0] == 184.7 and r[3][0] == 50 and got[1][0] == 200
