import pandas as pd
import pytest

from src.ai import memory
from src.data import dram

PAGE = """
<table><tr><td><span class="tab_time">DRAM Spot Price Last Update: Dec.15 2026    11:00 (GMT+8)</span></td></tr></table>
<table><tbody id="tb_NationalDramSpotPrice">
<tr><td>Item</td><td>Daily High</td><td>Daily Low</td><td>Session High</td><td>Session Low</td><td>Session Average</td><td>Session Change</td><td>History</td></tr>
<tr><td><a href="#"><img src="/chip.gif"> DDR5 16Gb (2Gx8) 4800/5600 </a></td><td>66.00</td><td>37.50</td><td>66.00</td><td>37.50</td><td>53.333</td>
<td class="tab_tr_font9"><img src="/Common/Images/down.gif"><br> -1.24 % </td><td></td></tr>
<tr><td>DDR3 4Gb 1600</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1.5</td><td>0 %</td><td></td></tr>
</tbody></table>
<table><tr><td><span class="tab_time">Module Spot Price Last Update:Dec.7 2026    14:40 (GMT+8)</span></td></tr></table>
<table><tbody id="tb_ModuleSpotPrice">
<tr><td>Item</td><td>a</td><td>b</td><td>c</td><td>d</td><td>e</td><td>f</td><td>g</td></tr>
<tr><td>DDR5 RDIMM 32GB 4800/5600</td><td>1</td><td>1</td><td>1</td><td>1</td><td>1,565.0</td><td><img src="/up.gif"> 2.5 %</td><td></td></tr>
<tr><td>DDR5 UDIMM 16GB 4800/5600</td><td>279</td><td>225</td><td>279</td><td>225</td><td>243.667</td><td> 0 %</td><td></td></tr>
</tbody></table>
"""


def test_parse_reads_each_table_with_its_own_update_time():
    d = dram.parse(PAGE)
    chip = d[d.item == "DDR5 16Gb (2Gx8) 4800/5600"].iloc[0]
    assert chip.price == pytest.approx(53.333) and chip.change_pct == pytest.approx(-1.24) and chip.direction == "하락"
    assert chip.date == pd.Timestamp("2026-12-15 11:00")
    mod = d[d.item == "DDR5 RDIMM 32GB 4800/5600"].iloc[0]
    assert mod.date == pd.Timestamp("2026-12-07 14:40") and mod.direction == "상승" and mod.kind == "module"
    assert "DDR3 4Gb 1600" not in set(d.item)  # 관심 품목만


def test_summary_uses_last_value_per_day_and_lookbacks():
    item = "DDR5 16Gb (2Gx8) 4800/5600"
    d = pd.DataFrame({"item": item, "kind": "chip",
                      "date": pd.to_datetime(["2026-11-01 10:00", "2026-12-01 10:00", "2026-12-08 10:00", "2026-12-15 10:00", "2026-12-15 18:00"]),
                      "price": [50.0, 60.0, 55.0, 40.0, 44.0]})
    r = memory.summary(d).iloc[0]
    assert r["현물가(USD)"] == 44.0  # 같은 날 마지막 값
    assert r["1주%"] == pytest.approx(-20.0)
    assert r["1개월%"] == pytest.approx((44 / 50 - 1) * 100)  # 11/15 이전 마지막 = 11/01
    assert r["3개월%"] is None
    assert r["관측 고점"] == 60.0 and r["고점 대비%"] == pytest.approx((44 / 60 - 1) * 100)
