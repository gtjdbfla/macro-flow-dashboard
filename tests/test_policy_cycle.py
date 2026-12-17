import pandas as pd

from scoring import policy_cycle as pc


def _rate(points):
    idx = pd.date_range("1990-01-01", "2026-12-31", freq="D")
    s = pd.Series(float("nan"), index=idx)
    for d, v in points:
        s.loc[d] = v
    return s.ffill().dropna()


def test_cycles_group_same_direction_and_measure_hold():
    r = _rate([("1990-01-01", 5.0), ("1994-02-01", 5.25), ("1994-05-01", 5.5), ("1995-07-01", 5.25), ("2000-01-01", 5.5)])
    c = pc.cycles(r)
    assert list(c.dir) == [1, -1, 1]
    assert c.iloc[0].n == 2 and c.iloc[0].bp == 50
    assert abs(c.iloc[0].hold_months - 14.0) < 0.6   # 1994-05 마지막 인상 → 1995-07 첫 인하


def test_phase_turns_to_hold_after_four_months():
    r = _rate([("1990-01-01", 5.0), ("2026-01-01", 4.0), ("2026-09-17", 4.25)])
    assert pc.current(r, today="2026-12-01")["phase"] == "긴축 진행"
    assert pc.current(r, today="2027-03-01")["phase"] == "고점 동결(긴축 유지)"
