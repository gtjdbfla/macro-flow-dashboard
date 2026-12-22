from src.ai import scenario as sc


def _x(**kw):
    x = {"levels": {"F7": "긍정", "F15": "정상"}, "nvda_rev_yoy": 0.93, "hy_vs_low_bp": 120.0, "f9_wide": 3, "merton_pct": {"ORCL": 97.0, "CRWV": 88.0},
         "dram_dd": -13.3, "real_20d_bp": -7.0, "hy_20d_bp": 57.0, "spx_trend": "이탈", "core_cpi_mom": 0.24}
    x.update(kw)
    return x


def _by(conds):
    return {c["id"]: c for c in conds}


def test_current_values_match_registered_reading():
    c = sc.evaluate(_x())
    n = sc.counts(c)
    assert n["A"] == {"met": 3, "known": 3, "total": 4}  # A4(CAPEX 가이던스) 미입력
    assert n["B"]["met"] == 1 and _by(c)["B2"]["met"]
    assert n["C"]["met"] == 0
    assert _by(c)["B1"]["gap"] == "30bp 남음"


def test_thresholds_and_missing_inputs():
    c = _by(sc.evaluate(_x(hy_vs_low_bp=150.0, merton_pct={"ORCL": 96.0, "CRWV": 95.0}, dram_dd=-20.0, capex_guide=15.0)))
    assert c["B1"]["met"] and c["B3"]["met"] and c["B4"]["met"]
    assert c["A4"]["met"] is False
    c = _by(sc.evaluate({}))
    assert all(v["met"] is None for v in c.values())


def test_changes_lists_only_flipped_conditions():
    prev = sc.evaluate(_x())
    cur = sc.evaluate(_x(hy_vs_low_bp=160.0))
    assert [x["id"] for x in sc.changes(cur, prev)] == ["B1"]
    assert sc.changes(cur, None) == []
