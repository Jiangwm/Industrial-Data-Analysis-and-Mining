"""核对文字中的数字是否来自工具结果：诊断报告的文字字段与验收脚本中的回答都用它检查。

一个数字算“有来源”：来源（工具输出的 JSON、诊断服务的输出等）中存在某个数值 v，使文字中的数字等于 |v| 或 |v| × 100
（百分数）按文字中的小数位数四舍五入的结果，如 0.99712 → “99.7%”，172.3256 → “172.3”“172”。
自行换算或推算出的新数字（如把分钟换算成小时、两个值相减）没有来源。

提取数字前先去掉带数字的名称：轴承编号（Bearing1_3）、工况名（35Hz12kN）、特征列名（h_rms、h_band_0_1k_energy），
以及行首的列表序号（“1.”“2、”）。数字不带正负号，来源也取绝对值。
"""

from collections.abc import Iterable, Mapping
import json
import math
import re

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_IGNORED = (
    re.compile(r"Bearing\d+_\d+"),
    re.compile(r"\d+(?:\.\d+)?Hz\d+kN"),
    re.compile(r"(?<![A-Za-z0-9_])[hv]_[A-Za-z0-9_]+"),
    re.compile(r"(?m)^[ \t>]*(?:[-*+][ \t]+)?(?:\*\*)?\d+(?:[、）]|[.)](?=[ \t]|\*\*|$))"),
)


def strip_named_numbers(text: str) -> str:
    """去掉轴承编号、工况名、特征列名与行首列表序号。"""
    for pattern in _IGNORED:
        text = pattern.sub(" ", text)
    return text


def extract_numbers(text: str) -> list[str]:
    """文字中的数字（字符串，保留原有小数位数），按出现顺序。"""
    return NUMBER_RE.findall(strip_named_numbers(text))


def collect_numbers(obj) -> list[float]:
    """JSON 风格对象中的全部数值：数字叶子（不含布尔值），以及字符串中的数字（如错误信息里的快照范围）。

    字符串若本身是 JSON（工具输出）先解析再收集。
    """
    out: list[float] = []

    def walk(value) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            if math.isfinite(value):
                out.append(abs(float(value)))
        elif isinstance(value, str):
            text = value.strip()
            if text[:1] in "{[":
                try:
                    walk(json.loads(text))
                    return
                except ValueError:
                    pass
            out.extend(float(t) for t in extract_numbers(value))
        elif isinstance(value, Mapping):
            for v in value.values():
                walk(v)
        elif isinstance(value, Iterable):
            for v in value:
                walk(v)

    walk(obj)
    return out


def _decimals(token: str) -> int:
    return len(token.split(".")[1]) if "." in token else 0


def matches_value(token: str, value: float) -> bool:
    """token 是否等于 |value| 或 |value| × 100 按 token 的小数位数四舍五入的结果。"""
    x = float(token)
    tolerance = 0.5 * 10 ** -_decimals(token) + 1e-9
    v = abs(value)
    return abs(v - x) <= tolerance or abs(v * 100 - x) <= tolerance


def is_grounded(token: str, values: Iterable[float]) -> bool:
    return any(matches_value(token, v) for v in values)


def ungrounded_numbers(text: str, sources: Iterable) -> list[str]:
    """text 中没有来源的数字（去重，按出现顺序）。sources 为若干 JSON 风格对象或字符串。"""
    values = collect_numbers(list(sources))
    out = []
    for token in extract_numbers(text):
        if token not in out and not is_grounded(token, values):
            out.append(token)
    return out


def mentions_value(text: str, value: float, min_decimals: int = 0) -> bool:
    """text 中是否有数字等于 value 的四舍五入结果（只看至少 min_decimals 位小数的数字）。"""
    return any(_decimals(t) >= min_decimals and matches_value(t, value) for t in extract_numbers(text))
