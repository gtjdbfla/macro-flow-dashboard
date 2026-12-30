import ui


def test_tilde_pair_is_kept_as_text():
    assert ui.safe_tilde("폭 25~525bp, 0~36개월") == "폭 25&#126;525bp, 0&#126;36개월"


def test_single_code_and_strikethrough_untouched():
    assert ui.safe_tilde("2027~2028") == "2027~2028"
    assert ui.safe_tilde("`a~b~c`") == "`a~b~c`"
    assert ui.safe_tilde("~~취소~~") == "~~취소~~"
    assert ui.safe_tilde(None) is None


def test_guard_covers_module_and_columns():
    import streamlit as st
    from streamlit.delta_generator import DeltaGenerator
    for o in (st, DeltaGenerator):
        for nm in ("markdown", "caption"):
            assert getattr(getattr(o, nm), "_tilde", False)
