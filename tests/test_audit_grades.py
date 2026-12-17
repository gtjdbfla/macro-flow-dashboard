from src.ai import audit_grades as ag


def test_every_screen_key_exists_and_grades_follow_the_registered_rule():
    for k in list(ag.EW_KEY.values()) + [v for v in ag.MACRO_ROW_KEY.values() if v]:
        assert k in ag.AUDIT
    for k, a in ag.AUDIT.items():
        grade, lift = a[8], a[5]
        assert grade in ("검증됨", "단서", "없음", "반대")
        if grade == "검증됨":
            assert lift >= 1.3 and a[2] >= 8 and all(float(x) >= 1.2 for x in a[6].split("/") if x != "-"), k
        if grade == "단서":
            assert lift >= 1.3, k
        if grade == "없음":
            assert not (lift >= 1.3 and a[2] >= 8 and all(float(x) >= 1.2 for x in a[6].split("/") if x != "-")), k
