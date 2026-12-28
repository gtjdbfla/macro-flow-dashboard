import pandas as pd

from src.ai import keys, status


def test_better_direction():
    assert keys.better(0.9, 0.6, False) == "악화" and keys.better(0.5, 0.6, False) == "개선"
    assert keys.better(5, 3) == "개선" and keys.better(3, 3) == "악화" and keys.better(float("nan"), 3) == "판단 보류"


def test_cloud_state():
    assert keys.cloud_state(.6, .2, .4, .3) == "개선" and keys.cloud_state(.1, .2, .4, .3) == "혼재"
    assert keys.cloud_state(.1, .2, .2, .3) == "악화" and keys.cloud_state(.1, float("nan"), .2, .3) == "판단 보류"


def test_rows_are_six_with_known_states():
    import json

    from src.data import DATA_DIR
    fl = {f["id"]: f for f in json.loads((DATA_DIR / "results/ai_flags.json").read_text(encoding="utf-8"))["flags"]}
    hist = pd.read_parquet(DATA_DIR / "results/ai_history.parquet")
    r = keys.rows(hist, fl)
    assert len(r) == 6 and all(x[3] in status.KIND for x in r) and "nan" not in str(r)
    assert keys.rows(hist, {**fl, "F15": {"level": "보류"}})[4][3] == "판단 보류"


def test_cloud_state_with_numpy_values():
    import numpy as np
    f = np.float64
    assert keys.cloud_state(f(.59), f(.24), f(.38), f(.31)) == "개선"
    assert keys.cloud_state(f(.1), f(.24), f(.2), f(.31)) == "악화"
