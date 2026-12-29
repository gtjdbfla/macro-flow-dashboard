import os
from pathlib import Path

# 컨테이너에서는 /app/data(볼륨), 로컬에서는 저장소 data/.
DATA_DIR = Path(os.environ.get("MACRO_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))
PARQUET = DATA_DIR / "parquet"
PARQUET.mkdir(parents=True, exist_ok=True)


def keep_known(new, old, recent_days=15, price="close"):
    """새로 받은 자료에 없는 '최근' 날짜를 이미 저장한 값으로 채운다. 공급처가 마지막 날을 잠시 빈칸으로 보내도 받아 둔 값을 지우지 않는다.
    마지막 공통일 종가가 1% 넘게 다르면(분할·수정) 섞지 않고 새 자료만 쓴다."""
    import pandas as pd
    if old is None or old.empty or new.empty:
        return new
    common = new.index.intersection(old.index)
    if not len(common) or abs(old[price].loc[common[-1]] / new[price].loc[common[-1]] - 1) > 0.01:
        return new
    miss = old[(old.index >= new.index.max() - pd.Timedelta(days=recent_days)) & ~old.index.isin(new.index)]
    return pd.concat([new, miss]).sort_index() if len(miss) else new


LEASE_REVENUE = {"IREN", "APLD"}  # 임대 매출을 고객 계약 매출과 따로 공시해, 계약 매출 태그만 읽으면 총매출보다 작다


def prefer_total(got: dict, total: dict) -> dict:
    """{분기말: (값, 공시일, 태그)}. 총매출(Revenues)이 계약 매출보다 크거나 계약 매출이 없는 분기는 총매출을 쓴다."""
    out = dict(got)
    for end, x in total.items():
        if end not in out or x[0] > out[end][0] * 1.005:
            out[end] = x
    return out
