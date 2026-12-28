"""核对大模型写的文字是否有来源：诊断报告的文字字段、诊断页与质检页的对话回答和两个验收脚本共用。下面的规则说明以诊断智能体
为例（与诊断服务的输出对照）；质检智能体的规则见 NumberRules 与 idam.agents.quality_agent。

数字（number_findings）：
- 文字中的每个数字都要有来源：来源（工具输出的 JSON、诊断服务的输出等）中存在某个数值 v，使数字等于 |v| 按文字中的
  小数位数四舍五入的结果，如 172.3256 → “172.3”“172”。数字不带正负号，来源也取绝对值。
- 百分数（“97.2%”）只与比例型的来源比较：键名表示比例的字段（置信度、概率、寿命进度、归一化剩余寿命、相对容差等，
  见 FRACTION_KEY_PARTS）乘以 100，以及来源文字中的百分数。快照序号这类整数不能当作“100%”的来源。
  “100%”“0%”要求比例四舍五入到 1 位小数后仍为 100.0% / 0.0%（0.9972 不能写成 100%）。
- 分钟以外的时长（小时、天、周、月、秒、h、hour、day……，以及“每天”“每周”这类周期）一律不接受：诊断服务只给出分钟，
  这类时长只能是换算或编造的。
- 用汉字写的数量（“两小时”“十分钟”“三倍”“百分之九十”）一律不接受，因为无法与来源比较；“三个快照”这类其他量词不检查。
自行换算或推算出的新数字（如两个值相减）没有来源。提取数字前先去掉带数字的名称：轴承编号（Bearing1_3）、工况名
（35Hz12kN）、特征列名（h_rms、h_band_0_1k_energy），以及行首的列表序号（“1.”“2、”）。

类别（category_findings，对照诊断服务的结论 Facts）：
- 失效部位：只能出现诊断服务给出的失效部位名称（外圈、内圈、保持架、复合故障 / 复合）；未触发预测时不能出现任何失效部位名称。
- 风险等级（“高风险”“风险等级为中”“风险较低”）必须与诊断服务一致。
- 剩余寿命估计（“剩余寿命约 X 分钟”“还能运行 X 分钟”）必须等于 rul_pred_min 的四舍五入，不能把区间上下限说成估计值；
  未触发时不能给出。
- 已触发时不能说设备正常、无异常；未触发时不能说已触发、要停机或“失效部位为……”。
风险等级与状态的说法前面有否定词（同一分句内的不、未、无需……）或条件词（同一分句内的“……时”“则”，同一句内的
若、如果、一旦……）时不算。

这些是关键词规则，不理解句子：时间状语（“此前设备运行正常”）、跨分句的否定、同义改写（“问题出在外侧滚道”）、
没有“剩余寿命”字样的寿命数字都可能误判或漏判。

数字核对的规则（不算数字的名称、哪些键名是比例、是否检查时长与汉字数量、时间戳的核对）集中在 NumberRules 中，默认的
DEFAULT_RULES 为上面诊断智能体的规则；质检智能体（idam.agents.quality_agent）用自己的 NumberRules，另加质检的说法检查。
NumberRules 中只有质检智能体打开的两项（默认关闭，诊断智能体的规则不变）：
- 时间戳（timestamps）：来源与文字中的时间戳（“2026-12-28 08:37:00”“2026 年 12 月 28 日”“08:37”）先整体取出，
  其中的年、月、日、时、分、秒不算数字，也不作为其他数字的来源；文字中的每个时间都要与来源中的某个时间戳相同
  （只写到分钟时比较到分钟，只写日期时比较日期）。
- 时长有来源（minute_key_parts 不为 None）：分钟以外的时长（小时、天、周、秒……）只有在来源文字中原样出现（数字与
  单位相同）时才接受；“N 分钟”的 N 要等于键名含 minute_key_parts 中片段的字段（如 bucket_minutes），或来源文字中
  “N 分钟”的 N，不能只是碰巧等于别的数。
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
import json
import math
import re

from idam.bearing.diagnosis import RISK_LEVEL_ZH
from idam.bearing.metadata import COMPOUND, FAILURE_LOCATION_ZH

# ---------- 数字 ----------

NUMBER_RE = re.compile(r"(\d+(?:\.\d+)?)(\s*[%％])?")
_IGNORED = (
    re.compile(r"Bearing\d+_\d+"),
    re.compile(r"\d+(?:\.\d+)?Hz\d+kN"),
    re.compile(r"(?<![A-Za-z0-9_])[hv]_[A-Za-z0-9_]+"),
    re.compile(r"(?m)^[ \t>]*(?:[-*+][ \t]+)?(?:\*\*)?\d+(?:[、）]|[.)](?=[ \t]|\*\*|$))"),
)
# 键名中含这些片段的字段是 0~1 的比例，可以写成百分数；它们的子项（如各失效部位的概率）也是
FRACTION_KEY_PARTS = ("confidence", "probabilit", "progress", "rul_norm", "rel_tolerance", "coverage", "accuracy", "quantile")


@dataclass(frozen=True)
class NumberRules:
    """数字核对的规则。

    ignored：提取数字前先去掉的带数字的名称（正则）；fraction_key_parts：键名含这些片段的字段是比例，可写成百分数；
    check_durations、check_chinese_numbers：是否检查时长、用汉字写的数量；
    timestamps：时间戳整体核对，其中的数字不算数字、也不作为来源（见模块说明）；
    minute_key_parts：None 时分钟以外的时长一律拒绝（诊断智能体）；给出时改为时长须有来源（见模块说明）。
    """

    ignored: tuple[re.Pattern, ...] = _IGNORED
    fraction_key_parts: tuple[str, ...] = FRACTION_KEY_PARTS
    check_durations: bool = True
    check_chinese_numbers: bool = True
    timestamps: bool = False
    minute_key_parts: tuple[str, ...] | None = None

    def extend(self, ignored: Iterable[re.Pattern] = (), fraction_key_parts: Iterable[str] = (),
               **changes) -> "NumberRules":
        """在本规则上增加不算数字的名称与比例键名，或改变其他设置（check_durations、timestamps 等）。"""
        return replace(self, ignored=(*self.ignored, *ignored),
                       fraction_key_parts=(*self.fraction_key_parts, *fraction_key_parts), **changes)


DEFAULT_RULES = NumberRules()   # 诊断智能体（诊断报告与对话回答）的规则

_CN_DIGITS = "零〇一二两三四五六七八九十百千万"
_TIME_UNITS = r"(?:小时|钟头|天|日|周|星期|月|年|秒|[Hh]ours?|hrs?|h|[Dd]ays?|[Ww]eeks?)(?![A-Za-z])"
DURATION_RE = re.compile(
    rf"(?:\d+(?:\.\d+)?|[{_CN_DIGITS}半几数]+)\s*(?:个\s*)?(?:多\s*)?(?:半\s*)?{_TIME_UNITS}|每\s*(?:小时|天|日|周|星期|月|年)"
)
MINUTES_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:个\s*)?(?:多\s*)?(?:分钟|min(?![A-Za-z]))")
CN_QUANTITY_RE = re.compile(
    rf"(?<!第)[{_CN_DIGITS}]+(?:\s*点\s*[{_CN_DIGITS}]+)?\s*(?:个\s*)?(?:分钟|秒|小时|钟头|天|日|周|星期|月|年|倍(?!频)|[%％])"
    rf"|百分之\s*[{_CN_DIGITS}点]+"
)
_CLOCK = r"\d{1,2}:\d{2}(?::\d{2})?"
TIMESTAMP_RE = re.compile(
    r"(?<![\d.:])(?:"
    rf"\d{{4}}-\d{{1,2}}-\d{{1,2}}(?:[ T]{_CLOCK})?"                              # 2026-12-28 08:37:00
    rf"|(?:\d{{4}}\s*年\s*)?\d{{1,2}}\s*月\s*\d{{1,2}}\s*日(?:\s*{_CLOCK})?"         # 2026 年 12 月 28 日 08:37
    rf"|{_CLOCK}"                                                                   # 08:37、08:37:00
    r")(?![\d:])"
)


@dataclass(frozen=True)
class TimeMention:
    """文字中的一个时间：日期 (年, 月, 日)（年可为 None）与时刻 (时, 分, 秒)（秒可为 None），没写的部分为 None。"""

    text: str
    date: tuple[int | None, int, int] | None
    clock: tuple[int, int, int | None] | None

    @classmethod
    def parse(cls, text: str) -> "TimeMention":
        date = re.match(r"(?:(\d{4})\s*[-年]\s*)?(\d{1,2})\s*[-月]\s*(\d{1,2})", text) if re.search(r"[-月]", text) else None
        clock = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", text)
        return cls(
            text.strip(),
            None if date is None else (int(date[1]) if date[1] else None, int(date[2]), int(date[3])),
            None if clock is None else (int(clock[1]), int(clock[2]), int(clock[3]) if clock[3] else None),
        )

    def matches(self, source: "TimeMention") -> bool:
        """是否与来源中的时间戳 source 相同（只比较本时间写出的部分）。"""
        if self.date is not None:
            if source.date is None:
                return False
            year, month, day = self.date
            if (month, day) != source.date[1:] or (year is not None and source.date[0] not in (None, year)):
                return False
        if self.clock is None:
            return self.date is not None
        if source.clock is None:
            return False
        hour, minute, second = self.clock
        return (hour, minute) == source.clock[:2] and (second is None or source.clock[2] in (None, second))


def time_mentions(text: str) -> list[TimeMention]:
    """文字中的时间戳（TIMESTAMP_RE），按出现顺序。"""
    return [TimeMention.parse(m.group(0)) for m in TIMESTAMP_RE.finditer(text)]


def strip_named_numbers(text: str, rules: NumberRules = DEFAULT_RULES) -> str:
    """去掉不算数字的名称（默认为轴承编号、工况名、特征列名与行首列表序号；rules.timestamps 时先去掉时间戳）。"""
    if rules.timestamps:
        text = TIMESTAMP_RE.sub(" ", text)
    for pattern in rules.ignored:
        text = pattern.sub(" ", text)
    return text


@dataclass(frozen=True)
class NumberToken:
    """文字中的一个数字：原文（保留小数位数）与是否带百分号。"""

    text: str
    percent: bool = False

    @property
    def value(self) -> float:
        return float(self.text)

    @property
    def decimals(self) -> int:
        return len(self.text.split(".")[1]) if "." in self.text else 0

    def __str__(self) -> str:
        return self.text + ("%" if self.percent else "")


def number_tokens(text: str, rules: NumberRules = DEFAULT_RULES) -> list[NumberToken]:
    """文字中的数字，按出现顺序。"""
    return [NumberToken(m.group(1), bool(m.group(2))) for m in NUMBER_RE.finditer(strip_named_numbers(text, rules))]


def extract_numbers(text: str, rules: NumberRules = DEFAULT_RULES) -> list[str]:
    """文字中的数字（字符串，保留原有小数位数，百分数带 %），按出现顺序。"""
    return [str(t) for t in number_tokens(text, rules)]


def rounds_to(written: float, decimals: int, value: float) -> bool:
    """written（写出 decimals 位小数）是否等于 value 按 decimals 位四舍五入的结果。诊断报告的数据字段校验也用它。"""
    return abs(float(value) - float(written)) <= 0.5 * 10 ** -decimals + 1e-9


@dataclass
class SourceNumbers:
    """来源中的数值：values 为全部数值（绝对值），fractions 为其中可写成百分数的比例。

    以下只在对应的规则打开时收集：times 为来源文字中的时间戳（rules.timestamps）；minutes 为分钟数（键名含
    rules.minute_key_parts 中片段的字段，以及来源文字中“N 分钟”的 N），durations 为来源文字中分钟以外的时长
    （去掉空白与“个”，如“2小时”）。
    """

    values: list[float]
    fractions: list[float]
    times: list[TimeMention] = field(default_factory=list)
    minutes: list[float] = field(default_factory=list)
    durations: set[str] = field(default_factory=set)


def _is_fraction_key(key, parts: tuple[str, ...] = FRACTION_KEY_PARTS) -> bool:
    return isinstance(key, str) and any(part in key for part in parts)


def _duration_key(text: str) -> str:
    return re.sub(r"[\s个]", "", text)


def collect_numbers(obj, rules: NumberRules = DEFAULT_RULES) -> SourceNumbers:
    """JSON 风格对象中的全部数值：数字叶子（不含布尔值），以及字符串中的数字（如说明文字里的规则数值）。

    字符串若本身是 JSON（工具输出）先解析再收集。键名表示比例的字段（rules.fraction_key_parts）及其子项、
    以及字符串中带 % 的数字另记为比例。rules.timestamps、rules.minute_key_parts 打开时另收集时间戳与时长。
    """
    out = SourceNumbers([], [])
    minute_parts = rules.minute_key_parts

    def walk(value, fraction: bool, minute: bool) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            if math.isfinite(value):
                out.values.append(abs(float(value)))
                if fraction:
                    out.fractions.append(abs(float(value)))
                if minute:
                    out.minutes.append(abs(float(value)))
        elif isinstance(value, str):
            text = value.strip()
            if text[:1] in "{[":
                try:
                    walk(json.loads(text), fraction, minute)
                    return
                except ValueError:
                    pass
            for token in number_tokens(value, rules):
                if token.percent:
                    out.fractions.append(token.value / 100)
                else:
                    out.values.append(token.value)
            if rules.timestamps:
                out.times += time_mentions(value)
            if minute_parts is not None:
                stripped = strip_named_numbers(value, rules)
                out.minutes += [float(m.group(1)) for m in MINUTES_RE.finditer(stripped)]
                out.durations |= {_duration_key(m.group(0)) for m in DURATION_RE.finditer(stripped)}
        elif isinstance(value, Mapping):
            for k, v in value.items():
                walk(v, fraction or _is_fraction_key(k, rules.fraction_key_parts),
                     minute or (minute_parts is not None and _is_fraction_key(k, minute_parts)))
        elif isinstance(value, Iterable):
            for v in value:
                walk(v, fraction, minute)

    walk(obj, False, False)
    return out


def matches_value(token: NumberToken, value: float) -> bool:
    """token 是否等于 value 的四舍五入结果：普通数字比较 |value|，百分数比较 |value| × 100（value 应为比例）。"""
    v = abs(value) * 100 if token.percent else abs(value)
    if token.percent and token.value in (0.0, 100.0):  # “100%”“0%”：比例到 1 位小数仍为 100.0% / 0.0% 才算
        return rounds_to(token.value, max(token.decimals, 1), v)
    return rounds_to(token.value, token.decimals, v)


def is_grounded(token: NumberToken, sources: SourceNumbers) -> bool:
    return any(matches_value(token, v) for v in (sources.fractions if token.percent else sources.values))


def _ungrounded(text: str, numbers: SourceNumbers, rules: NumberRules) -> list[str]:
    out: list[str] = []
    for token in number_tokens(text, rules):
        if str(token) not in out and not is_grounded(token, numbers):
            out.append(str(token))
    return out


def ungrounded_numbers(text: str, sources: Iterable, rules: NumberRules = DEFAULT_RULES) -> list[str]:
    """text 中没有来源的数字（去重，按出现顺序，百分数带 %）。sources 为若干 JSON 风格对象或字符串。"""
    return _ungrounded(text, collect_numbers(list(sources), rules), rules)


def mentions_value(text: str, value: float, min_decimals: int = 0, percent: bool = False) -> bool:
    """text 中是否有数字等于 value 的四舍五入结果（只看至少 min_decimals 位小数的数字）。

    percent 为 True 时 value 是比例，写成百分数（“99.7%”）或原值（“0.9972”）都算。
    """
    return any(
        t.decimals >= min_decimals and (t.percent == percent or not t.percent) and matches_value(t, value)
        for t in number_tokens(text)
    )


def mentions_integer(text: str, n: int) -> bool:
    """text 中是否有一个完整的整数等于 n（不算小数、百分数，也不算更长数字的一部分，如 64 不匹配 164、6.4）。"""
    return any(t.decimals == 0 and not t.percent and int(t.text) == n for t in number_tokens(text))


# ---------- 发现的问题 ----------

KIND_NUMBER = "number"
KIND_TIME = "time"
KIND_DURATION = "duration"
KIND_CN_NUMBER = "chinese_number"
KIND_RUL = "rul"
KIND_LOCATION = "location"
KIND_RISK = "risk"
KIND_STATUS = "status"


@dataclass(frozen=True)
class Finding:
    """文字中的一类问题。label 为不含具体数字与失效部位名称的说明（可写进诊断报告），items 为文字中出问题的片段。"""

    kind: str
    label: str
    items: tuple[str, ...] = ()

    def describe(self) -> str:
        return f"{self.label}：{'、'.join(self.items)}" if self.items else self.label


def _unique(items: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(i.strip() for i in items))


def _duration_items(stripped: str, numbers: SourceNumbers, rules: NumberRules, bad_numbers: list[str]) -> tuple[str, ...]:
    """不接受的时长：minute_key_parts 为 None 时为分钟以外的全部时长；否则为来源文字中没有的分钟以外的时长，以及
    N 不等于来源中任何分钟数的“N 分钟”（N 已作为没有来源的数字提示过的不重复列出）。"""
    durations = [m.group(0) for m in DURATION_RE.finditer(stripped)]
    if rules.minute_key_parts is None:
        return _unique(durations)
    items = [d for d in durations if _duration_key(d) not in numbers.durations]
    for m in MINUTES_RE.finditer(stripped):
        token = NumberToken(m.group(1))
        if str(token) not in bad_numbers and not any(matches_value(token, v) for v in numbers.minutes):
            items.append(m.group(0))
    return _unique(items)


def number_findings(text: str, sources: Iterable, rules: NumberRules = DEFAULT_RULES) -> list[Finding]:
    """没有来源的数字，以及（按 rules）没有来源的时间、不接受的时长、用汉字写的数量。"""
    numbers = collect_numbers(list(sources), rules)
    findings = []
    bad = _ungrounded(text, numbers, rules)
    if bad:
        findings.append(Finding(KIND_NUMBER, "没有来源的数字", tuple(bad)))
    if rules.timestamps:
        times = _unique(t.text for t in time_mentions(text) if not any(t.matches(s) for s in numbers.times))
        if times:
            findings.append(Finding(KIND_TIME, "来源中没有的时间", times))
    stripped = strip_named_numbers(text, rules)
    if rules.check_durations:
        items = _duration_items(stripped, numbers, rules, bad)
        if items:
            label = "分钟以外的时长" if rules.minute_key_parts is None else "来源中没有的时长"
            findings.append(Finding(KIND_DURATION, label, items))
    if rules.check_chinese_numbers:
        items = _unique(m.group(0) for m in CN_QUANTITY_RE.finditer(stripped))
        if items:
            findings.append(Finding(KIND_CN_NUMBER, "用汉字写的数量", items))
    return findings


# ---------- 类别 ----------


@dataclass(frozen=True)
class Facts:
    """文字应与之一致的诊断结论：是否触发预测、失效部位（英文取值）、风险等级（low / medium / high）与剩余寿命估计（分钟）。"""

    triggered: bool
    failure_location: str | None = None
    risk_level: str | None = None
    rul_pred_min: float | None = None

    @classmethod
    def of(cls, report) -> "Facts":
        """由 DiagnosisReport、它的 to_dict() 或 diagnose_bearing 工具的输出构造。"""
        get = report.get if isinstance(report, Mapping) else lambda name: getattr(report, name, None)
        return cls(bool(get("triggered")), get("failure_location"), get("risk_level"), get("rul_pred_min"))


# 失效部位 → 文字中可能出现的名称（复合故障也常写作“复合”）
LOCATION_NAMES = {code: (name,) for code, name in FAILURE_LOCATION_ZH.items()} | {COMPOUND: (FAILURE_LOCATION_ZH[COMPOUND], "复合")}
RISK_FROM_ZH = {zh: code for code, zh in RISK_LEVEL_ZH.items()}

_RISK_RE = re.compile(
    r"风险(?:等级)?\s*(?:为|是|：|:|属于|处于|达到|升为|升至|降为|较|偏|很|仍为|仍是)?\s*(?P<a>低|中|高)(?![于温频速峰])"
    r"|(?:(?<![\u4e00-\u9fff])|(?<=[为是于属处达至入成到较偏]))(?P<b>中)等?\s*风险"
    r"|(?<![降减提])(?P<c>低|高)\s*风险"
)
_NORMAL_CLAIM_RE = re.compile(
    r"(?:设备|轴承)(?:运行|工作|状态|目前|当前|现在|仍然|仍|基本|整体|处于|一切)*\s*(?:为|是|：|:)?\s*正常"
    r"|运行正常|状态正常|一切正常|无异常|没有异常|未见异常|未发现异常|未出现异常"
)
_TRIGGERED_CLAIM_RE = re.compile(
    r"已(?:经)?触发|触发了|停机"
    r"|失效部位\s*(?:判为|判断为|判定为|预测为|为|是|：|:)(?!\s*(?:空|无|未|什么|哪|null|None|—|-))"
)
_RUL_CLAIM_RE = re.compile(
    r"(?:剩余寿命|还能(?:运行|使用|用|工作))(?:的)?(?:点估计|估计值|预测值|估计|预测)?\s*"
    r"(?:为|是|约为|约|大约|大概|：|:|还有|仅剩|只有|只剩)?\s*(?:约\s*)?(\d+(?:\.\d+)?)\s*分钟"
)
_CLAUSE_END = "，。；！？,;!?\n"
_SENTENCE_END = "。；！？;!?\n"
_NEGATION = ("不", "未", "没", "无", "非", "否", "勿", "别")
_CLAUSE_CONDITION = ("则", "将", "才", "时")                                         # 只作用于所在分句
_SENTENCE_CONDITION = ("若", "如果", "假如", "倘若", "一旦", "届时", "否则", "如需")  # 作用于整句（“若……，再……”）
_NOT_MARKERS = re.compile(r"时间|时长|时刻|及时|随时|同时|暂时|实时|小时|时段|按时|准时|定时|此时|未来|无论")


def _hedged(text: str, start: int) -> bool:
    """start 处的说法前面是否有否定或条件词：否定词与“则、将、时”只看同一分句，“若、如果、一旦……”看同一句。"""
    clause = _NOT_MARKERS.sub("", text[max(text.rfind(c, 0, start) for c in _CLAUSE_END) + 1: start])
    sentence = _NOT_MARKERS.sub("", text[max(text.rfind(c, 0, start) for c in _SENTENCE_END) + 1: start])
    return any(m in clause for m in _NEGATION + _CLAUSE_CONDITION) or any(m in sentence for m in _SENTENCE_CONDITION)


def _plain(text: str) -> str:
    return strip_named_numbers(text).replace("*", "").replace("`", "")


def location_mentions(text: str) -> list[str]:
    """文字中出现的失效部位（英文取值，按 FAILURE_LOCATION_ZH 的顺序）。"""
    text = text.replace(FAILURE_LOCATION_ZH[COMPOUND], "复合")
    return [code for code, names in LOCATION_NAMES.items() if any(n in text for n in names)]


def risk_claims(text: str) -> list[str]:
    """文字中肯定的风险等级说法（low / medium / high，去重，按出现顺序）。"""
    text = _plain(text)
    out = []
    for m in _RISK_RE.finditer(text):
        level = RISK_FROM_ZH[m.group("a") or m.group("b") or m.group("c")]
        if not _hedged(text, m.start()) and level not in out:
            out.append(level)
    return out


def rul_claims(text: str) -> list[str]:
    """文字中作为剩余寿命估计写出的分钟数（“剩余寿命约 53.7 分钟”中的 53.7）。区间（“区间 18.5~125.8 分钟”）不算。"""
    return [m.group(1) for m in _RUL_CLAIM_RE.finditer(_plain(text))]


def _claims(pattern: re.Pattern, text: str) -> list[str]:
    return list(dict.fromkeys(m.group(0).strip() for m in pattern.finditer(text) if not _hedged(text, m.start())))


def affirmed_claims(pattern: re.Pattern, text: str) -> list[str]:
    """text 中与 pattern 匹配、前面没有否定或条件词（规则同风险等级与状态的说法）的片段，去重，按出现顺序。"""
    return _claims(pattern, _plain(text))


def category_findings(text: str, facts: Iterable[Facts], allowed_locations: Iterable[str] = ()) -> list[Finding]:
    """与诊断结论矛盾的失效部位、风险等级、剩余寿命估计与状态说法。

    facts 可以有多个（如对话中先后诊断了不同的快照），说法与其中任何一个一致就不算矛盾。facts 为空时不检查。
    allowed_locations 为另外允许出现的失效部位（英文取值），如用户问题中提到的失效部位。
    """
    facts = list(facts)
    if not facts:
        return []
    plain = _plain(text)
    triggered = [f for f in facts if f.triggered]
    findings = []

    allowed = {f.failure_location for f in triggered} | set(allowed_locations)
    other = [code for code in location_mentions(plain) if code not in allowed]
    if other:
        label = "诊断服务给出的失效部位以外的失效部位名称" if triggered else "未触发预测时的失效部位名称"
        findings.append(Finding(KIND_LOCATION, label, tuple(FAILURE_LOCATION_ZH[c] for c in other)))

    levels = {f.risk_level for f in facts}
    wrong = [RISK_LEVEL_ZH[level] for level in risk_claims(plain) if level not in levels]
    if wrong:
        findings.append(Finding(KIND_RISK, "与诊断服务不同的风险等级", tuple(wrong)))

    claimed = rul_claims(plain)
    if claimed:
        if not triggered:
            findings.append(Finding(KIND_RUL, "未触发预测时的剩余寿命", tuple(f"{c} 分钟" for c in claimed)))
        else:
            bad = [
                c for c in claimed
                if not any(f.rul_pred_min is not None and matches_value(NumberToken(c), f.rul_pred_min) for f in triggered)
            ]
            if bad:
                findings.append(Finding(KIND_RUL, "与诊断服务不一致的剩余寿命估计", tuple(f"{c} 分钟" for c in bad)))

    if len(triggered) == len(facts):
        items = _claims(_NORMAL_CLAIM_RE, plain)
        if items:
            findings.append(Finding(KIND_STATUS, "已触发预测时表示设备正常的说法", tuple(items)))
    if not triggered:
        items = _claims(_TRIGGERED_CLAIM_RE, plain)
        if items:
            findings.append(Finding(KIND_STATUS, "未触发预测时表示已触发的说法", tuple(items)))
    return findings


def check_text(text: str, sources: Iterable, facts: Iterable[Facts] = (), allowed_locations: Iterable[str] = ()) -> list[Finding]:
    """number_findings + category_findings。"""
    return number_findings(text, sources) + category_findings(text, facts, allowed_locations)
