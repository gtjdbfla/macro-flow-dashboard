"""미국 컴퓨터·주변기기 설비투자(BEA 국민계정, FRED B935RC1Q027SBEA). 서버·AI 하드웨어 투자를 정부가 집계한 값이라 빅테크 공시와 독립적인 교차 확인이 된다.
단위: 10억 달러(연율, 계절조정, 명목). 분기 자료이고 BEA가 개정하므로 공표 시점(vintage)을 보존하고, 화면에는 관측 분기마다 가장 최근 공표본을 쓴다.
표시 전용(docs/AI_PROFITABILITY.md 2026-12-05). 범위는 미국 내 기업 전체의 컴퓨터류 투자라 AI 투자만의 값이 아니다."""
import pandas as pd

from src.data import PARQUET

SERIES = "B935RC1Q027SBEA"


def computers_investment() -> pd.DataFrame:
    """관측 분기별 최신 공표본과 전년비·전기비. 컬럼: date, value, yoy, qoq, first_print, revised_pct(첫 공표 대비 개정률)."""
    path = PARQUET / f"fredv_{SERIES}.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["date", "value", "yoy", "qoq", "first_print", "revised_pct"])
    d = pd.read_parquet(path).sort_values(["date", "available_at"])
    first = d.drop_duplicates("date", keep="first").set_index("date")["value"]
    last = d.drop_duplicates("date", keep="last").set_index("date")["value"].sort_index()
    out = pd.DataFrame({"value": last})
    out["yoy"] = last / last.shift(4) - 1
    out["qoq"] = last / last.shift(1) - 1
    out["first_print"] = first.reindex(out.index)
    out["revised_pct"] = out.value / out.first_print - 1
    return out.reset_index(names="date")
