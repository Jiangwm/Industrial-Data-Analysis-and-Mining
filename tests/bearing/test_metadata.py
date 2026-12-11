"""S1 轴承部分：元数据常量表与理论故障特征频率，以数据集文档为准。"""

from pathlib import Path
import re

import pytest

from idam.bearing.metadata import BEARINGS, COMPOUND, CONDITIONS, FAILURE_LOCATION_ZH, fault_frequencies

DOC = Path(__file__).resolve().parents[2] / "docs" / "XJTU-SY" / "01_dataset_metadata.md"

# 第 4 节明细表，如：| 1 | `35Hz12kN/Bearing1_1` | 123 | 2 h 3 min | 外圈 | Outer race | ...
BEARING_ROW = re.compile(r"^\| (\d) \| `([^/`]+)/(Bearing\d_\d)` \| ([\d,]+) \| [^|]+\| ([^|]+?) \|", re.M)
# 第 3.2 节故障频率表，如：| 工况 1 (`35Hz12kN`) | 35.00 | 13.49 | **107.91** | 172.09 | 72.33 |
FREQ_ROW = re.compile(r"^\| 工况 \d \(`([^`]+)`\) \|(.+)\|\s*$", re.M)

ZH_TO_LOCATION = {zh: code for code, zh in FAILURE_LOCATION_ZH.items()}


def doc_failure_location(zh: str) -> str:
    """文档中多个部件用顿号分隔（如“内圈、外圈”），即复合故障。"""
    return COMPOUND if "、" in zh else ZH_TO_LOCATION[zh]


def test_bearing_table_matches_dataset_doc():
    rows = BEARING_ROW.findall(DOC.read_text(encoding="utf-8"))
    assert len(rows) == 15

    for number, condition, bearing_id, count, location_zh in rows:
        bearing = BEARINGS[bearing_id]
        assert bearing.condition == condition
        assert CONDITIONS[condition].number == int(number)
        assert bearing.lifetime_min == int(count.replace(",", ""))
        assert bearing.failure_location == doc_failure_location(location_zh.strip())
    assert set(BEARINGS) == {row[2] for row in rows}


def test_fault_frequencies_match_dataset_doc():
    rows = FREQ_ROW.findall(DOC.read_text(encoding="utf-8"))
    assert len(rows) == 3

    for condition, cells in rows:
        shaft_freq, ftf, bpfo, bpfi, bsf = (float(c.strip(" *")) for c in cells.split("|"))
        assert CONDITIONS[condition].shaft_freq == shaft_freq
        freqs = fault_frequencies(shaft_freq)
        assert freqs["FTF"] == pytest.approx(ftf, abs=0.006)
        assert freqs["BPFO"] == pytest.approx(bpfo, abs=0.006)
        assert freqs["BPFI"] == pytest.approx(bpfi, abs=0.006)
        assert freqs["BSF"] == pytest.approx(bsf, abs=0.006)
