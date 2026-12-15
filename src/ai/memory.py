"""메모리 현물가 요약(표시 전용, 판정 없음). 입력은 src/data/dram.py가 쌓은 dram_spot.parquet."""
import pandas as pd

from src.data import PARQUET

ORDER = ("DDR5 16Gb (2Gx8) 4800/5600", "DDR5 16Gb (2Gx8) eTT", "DDR4 16Gb (2Gx8) 3200", "DDR4 16Gb (2Gx8) eTT",
         "DDR5 RDIMM 32GB 4800/5600", "DDR5 UDIMM 16GB 4800/5600")
LOOKBACK = {"1주": 7, "1개월": 30, "3개월": 91}


def history() -> pd.DataFrame:
    f = PARQUET / "dram_spot.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["date", "item", "kind", "price"])


def daily(d: pd.DataFrame) -> pd.DataFrame:
    """품목별 하루 마지막 값(칩은 하루 여러 번 갱신된다)."""
    d = d.assign(day=pd.to_datetime(d.date).dt.normalize()).sort_values("date")
    return d.groupby(["item", "day"], as_index=False).last()


def summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item in ORDER:
        s = daily(d[d.item == item]).set_index("day").price
        if s.empty:
            continue
        last_day, last = s.index[-1], float(s.iloc[-1])
        row = {"품목": item, "구분": "모듈" if "DIMM" in item else "칩", "기준일": last_day, "현물가(USD)": last}
        for name, days in LOOKBACK.items():
            past = s.loc[:last_day - pd.Timedelta(days=days)]
            row[f"{name}%"] = (last / past.iloc[-1] - 1) * 100 if len(past) else None
        row["관측 고점"], row["고점일"] = float(s.max()), s.idxmax()
        row["고점 대비%"] = (last / s.max() - 1) * 100
        rows.append(row)
    return pd.DataFrame(rows)
