from scoring import fed_summary as fs


def test_direction_rules():
    assert fs.dir_dots(4.25, 4.73, 4.23) == fs.INC                       # 정점이 지금보다 높음
    assert fs.dir_dots(4.25, 4.25, 3.9) == fs.CUT                        # 정점 없이 다음 해가 낮음
    assert fs.dir_dots(4.25, 4.30, 4.25) == fs.HOLD
    assert [fs.dir_market(g) for g in (0.6, 0.3, 0.0, -0.4)] == [fs.INC, fs.HOLD, "동결", fs.CUT]
    assert fs.dir_taylor([1.4, 2.2], [-0.1, 0.7]) == fs.MIX              # 근원 PCE만 규칙이 높음
    assert fs.dir_taylor([1.4, 2.2], [1.1, 1.5]) == fs.INC
    assert fs.dir_taylor([0.2, 0.5], [0.0, 0.1]) == fs.NEU
    assert fs.dir_taylor([-1.5, -2.0], [-1.1, -1.2]) == fs.CUT


def test_conditions_and_credit_and_counts():
    rows = [{"side": "인상·동결", "met": m} for m in (True, True, True, False)] + [{"side": "인하", "met": False}] * 3
    d, inc, cut = fs.dir_conditions(rows)
    assert (d, inc, cut) == (fs.HOLD, 3, 0)
    assert fs.dir_credit(120, 1.7, -0.2) == "인하 압박 없음" and fs.dir_credit(320, 1.7, -0.2) == "인하 압박"
    assert fs.counts([{"가리키는 방향": fs.INC}, {"가리키는 방향": fs.HOLD}, {"가리키는 방향": "인하 압박"}, {"가리키는 방향": "진행 초반"}]) == {fs.INC: 1, fs.HOLD: 1, fs.CUT: 1, "그 밖": 1}
