"""两个智能体的工具输出共用的 JSON 写法：浮点数保留 TOOL_FLOAT_DECIMALS 位小数（只为缩短输出），NaN / inf 写成 null。"""

from collections.abc import Mapping
import json
import math

TOOL_FLOAT_DECIMALS = 4


def round_floats(obj, decimals: int = TOOL_FLOAT_DECIMALS):
    """递归地把浮点数四舍五入到 decimals 位，NaN / inf 改为 None（输出可严格写成 JSON）。"""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return round(obj, decimals) if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {k: round_floats(v, decimals) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, decimals) for v in obj]
    if hasattr(obj, "item"):  # numpy 标量
        return round_floats(obj.item(), decimals)
    return obj


def to_json(payload) -> str:
    """payload 的浮点数四舍五入后写成严格合法的 JSON 字符串（中文不转义）。"""
    return json.dumps(round_floats(payload), ensure_ascii=False, allow_nan=False)
