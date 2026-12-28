import pandas as pd

from src.ai import events, scenario, status


def test_ai_states_follow_registered_rules():
    lv = {"F6": "강함", "F7": "긍정", "F16": "경고", "F1": "경고", "F2": "정상", "F9": "주의", "F11": "경고"}
    assert (status.demand(lv), status.recoup(lv), status.funding(lv)) == ("강함", "약함", "취약")  # F16은 수요 판정에 넣지 않는다
    assert status.demand({**lv, "F7": "중립"}) == "혼재"
    assert status.demand({"F6": "둔화", "F7": "둔화"}) == "약함"
    assert status.demand({"F6": "강함", "F7": "보류"}) == "판단 보류" == status.demand({})
    assert status.funding({"F9": "주의"}) == "주의" and status.funding({}) == "보통"


def test_ai_headline_follows_actual_changes():
    h = status.ai_headline("강함", 0.21, -1.0, 0.87, 0.10, "취약")
    assert "21% 늘었지만, 투자가 번 돈보다 빨리 늘어" in h and "현금은 줄었습니다" in h
    h = status.ai_headline("강함", 0.21, 1.0, 0.05, 0.20, "보통")
    assert "늘었고, 투자하고 남는 현금은 늘었습니다." in h and "빨리" not in h
    assert "8% 줄었고" in status.ai_headline("약함", -0.08, -1.0, -0.1, -0.2, "보통")
    assert "8% 줄었지만" in status.ai_headline("혼재", -0.08, 1.0, -0.3, -0.1, "주의")


def test_macro_headline_flips_question_with_phase():
    f = status.macro_headline
    assert "풀린다는 신호는 아직 없습니다" in f("긴축 진행", 3, 0, 5)
    assert "풀린다는 쪽 근거가 더 많습니다" in f("고점 동결(긴축 유지)", 1, 3, 5)
    assert "다시 조인다는 신호는 아직 없습니다" in f("완화 진행", 0, 3, 5) and "풀린다" not in f("완화 진행", 0, 0, 5)
    assert "엇갈립니다" in f("완화 진행", 2, 2, 5)


def test_stale_flags_only_late_series():
    assert status.stale([("a", "2026-12-22", 8), ("b", "2026-12-01", 8)], today="2026-12-28") == ["b(2026-12-01)"]


def test_fcf_text_counts_negative_quarters():
    i = pd.period_range("2025Q1", periods=4, freq="Q")
    assert "첫 분기 적자" in status.fcf_text(pd.Series([10, 5, 3, -2.0], index=i))
    assert "2번째 분기 적자" in status.fcf_text(pd.Series([10, -5, 3, -2.0], index=i))
    assert "적자" not in status.fcf_text(pd.Series([10, -5, 3, 2.0], index=i))


def test_upcoming_drops_past_and_holding_events():
    e = events.upcoming(("macro", "ai"), today="2026-12-28", n=3)
    assert len(e) == 3 and not e["사건"].str.contains("Fermi").any()
    assert "2027-01-26~27" not in events.upcoming(("macro", "ai"), today="2027-02-01")["시점"].tolist()


def test_spx_label_when_above_line_but_not_recovered():
    c = {x["id"]: x for x in scenario.evaluate({"spx_trend": "이탈", "spx_above": True, "spx_gap": " +0.5%"})}
    assert "아래" not in c["C3"]["now"] and c["C3"]["met"] is False


def test_invest_and_recoup_reason_match_numbers():
    s = lambda *v: status.invest(pd.Series(v))
    assert (s(87, 108), s(108, 87), s(-35, -27)) == ("가속", "둔화", "감소")
    assert "투자 규모의 영향" in status.recoup_why(3, 0.2, -1, "약함")
    assert "이익 자체가 줄어" in status.recoup_why(3, -0.3, -1, "약함")
    assert "모두 흑자" in status.recoup_why(0, 0.2, 1, "약함") and "낮은 편" in status.recoup_why(0, 0.2, 1, "약함")


def test_easing_with_hike_evidence_is_not_overstated():
    h = status.macro_headline("완화 진행", 2, 1, 5)
    assert "이어진 적이 없습니다" in h and "더 많습니다" not in h
    assert "다시 조인다는 쪽 근거가 더 많습니다" in status.macro_headline("저점 동결(완화 유지)", 2, 1, 5)


def test_quarter_tag_only_when_different():
    assert status.quarter_tag("2026-09-30", "2026Q3") == "" and status.quarter_tag("2026Q4", "2026Q3") == "(2026년 4분기)"


def test_events_cover_2027_and_manual_reminders():
    from src.ai import events
    for d in pd.date_range("2027-01-01", "2027-10-01", freq="MS"):
        assert len(events.upcoming(("macro", "ai"), today=d, n=3)) == 3
    due = events.manual_due("2026Q4", today="2027-02-12")
    assert {"빅테크 2027년 투자 계획", "Amazon 약정"} <= set(due["항목"])
    assert "Amazon 약정" not in set(events.manual_due("2026Q3", today="2026-12-28")["항목"])
