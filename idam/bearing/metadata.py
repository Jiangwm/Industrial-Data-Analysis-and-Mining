"""XJTU-SY 轴承元数据常量表。

数值以 docs/XJTU-SY/01_dataset_metadata.md 为准：采集参数见第 1 节，LDK UER204 几何参数见第 2 节，
工况参数见第 3.1 节，15 个轴承的明细见第 4 节。总寿命（分钟）等于该轴承的快照数。
"""

from dataclasses import dataclass
import math

FS = 25_600  # 采样频率，Hz
SNAPSHOT_SAMPLES = 32_768  # 每个快照的点数（1.28 s）
CHANNELS = ("h", "v")  # 水平、竖直通道（CSV 第 1、2 列）

# 失效部位：分类标签固定为 4 类（ADR-0001）
OUTER_RACE = "outer_race"
INNER_RACE = "inner_race"
CAGE = "cage"
COMPOUND = "compound"
FAILURE_LOCATIONS = (OUTER_RACE, INNER_RACE, CAGE, COMPOUND)
FAILURE_LOCATION_ZH = {OUTER_RACE: "外圈", INNER_RACE: "内圈", CAGE: "保持架", COMPOUND: "复合故障"}


@dataclass(frozen=True)
class BearingGeometry:
    """LDK UER204 几何参数，长度单位 mm。"""

    ball_diameter: float = 7.92  # d
    pitch_diameter: float = 34.55  # D
    n_balls: int = 8  # Z
    contact_angle_deg: float = 0.0  # α


GEOMETRY = BearingGeometry()


@dataclass(frozen=True)
class Condition:
    name: str  # 目录名，如 "35Hz12kN"
    number: int  # 工况编号 1/2/3
    rpm: int
    shaft_freq: float  # 转频 fr，Hz
    radial_load_kn: float


CONDITIONS: dict[str, Condition] = {
    c.name: c
    for c in (
        Condition("35Hz12kN", 1, 2100, 35.0, 12),
        Condition("37.5Hz11kN", 2, 2250, 37.5, 11),
        Condition("40Hz10kN", 3, 2400, 40.0, 10),
    )
}


@dataclass(frozen=True)
class Bearing:
    bearing_id: str
    condition: str  # 工况目录名
    lifetime_min: int  # 总寿命（分钟）= 快照数
    failure_location: str


BEARINGS: dict[str, Bearing] = {
    b.bearing_id: b
    for b in (
        Bearing("Bearing1_1", "35Hz12kN", 123, OUTER_RACE),
        Bearing("Bearing1_2", "35Hz12kN", 161, OUTER_RACE),
        Bearing("Bearing1_3", "35Hz12kN", 158, OUTER_RACE),
        Bearing("Bearing1_4", "35Hz12kN", 122, CAGE),
        Bearing("Bearing1_5", "35Hz12kN", 52, COMPOUND),  # 内圈 + 外圈
        Bearing("Bearing2_1", "37.5Hz11kN", 491, INNER_RACE),
        Bearing("Bearing2_2", "37.5Hz11kN", 161, OUTER_RACE),
        Bearing("Bearing2_3", "37.5Hz11kN", 533, CAGE),
        Bearing("Bearing2_4", "37.5Hz11kN", 42, OUTER_RACE),
        Bearing("Bearing2_5", "37.5Hz11kN", 339, OUTER_RACE),
        Bearing("Bearing3_1", "40Hz10kN", 2538, OUTER_RACE),
        Bearing("Bearing3_2", "40Hz10kN", 2496, COMPOUND),  # 内圈、滚动体、保持架、外圈
        Bearing("Bearing3_3", "40Hz10kN", 371, INNER_RACE),
        Bearing("Bearing3_4", "40Hz10kN", 1515, INNER_RACE),
        Bearing("Bearing3_5", "40Hz10kN", 114, OUTER_RACE),
    )
}


def get_bearing(bearing_id: str) -> Bearing:
    try:
        return BEARINGS[bearing_id]
    except KeyError:
        raise KeyError(f"未知的轴承编号 {bearing_id!r}，可选：{', '.join(BEARINGS)}") from None


def fault_frequencies(shaft_freq: float, geometry: BearingGeometry = GEOMETRY) -> dict[str, float]:
    """按标准运动学公式计算理论故障特征频率（Hz）：FTF、BPFO、BPFI、BSF。"""
    ratio = geometry.ball_diameter / geometry.pitch_diameter * math.cos(math.radians(geometry.contact_angle_deg))
    z = geometry.n_balls
    return {
        "FTF": shaft_freq / 2 * (1 - ratio),
        "BPFO": z / 2 * shaft_freq * (1 - ratio),
        "BPFI": z / 2 * shaft_freq * (1 + ratio),
        "BSF": geometry.pitch_diameter / (2 * geometry.ball_diameter) * shaft_freq * (1 - ratio**2),
    }


def bearing_fault_frequencies(bearing_id: str) -> dict[str, float]:
    """某轴承所属工况下的理论故障特征频率（Hz）。"""
    return fault_frequencies(CONDITIONS[get_bearing(bearing_id).condition].shaft_freq)
