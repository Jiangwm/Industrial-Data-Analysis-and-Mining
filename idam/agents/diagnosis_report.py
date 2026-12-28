"""诊断报告：大模型按固定字段输出 JSON，代码保证数字与诊断服务一致，再渲染成中文 Markdown。

固定字段（ReportDocument.to_dict()）：
- 数据字段：DiagnosisReport 的全部字段（REPORT_FIELDS）与 status。一律由代码从诊断服务的 DiagnosisReport 填入；
  大模型输出中若也带了这些字段，忽略其值，与诊断服务不一致时在 notes 中记录。
- 文字字段：summary（结论摘要）、basis（判断依据说明）、actions（处置建议列表），由大模型撰写，逐个用
  idam.agents.grounding.check_text 检查：每个数字都要能在诊断服务的输出中找到来源（百分数只对比例字段），不能有
  分钟以外的时长和汉字写的数量；失效部位、风险等级、剩余寿命估计与触发状态的说法不能与诊断服务矛盾；
  已触发时结论必须写明失效部位。不满足、或大模型输出不是合法 JSON、调用失败、没有配置大模型时，
  该字段改用模板文字（template_text），并在 notes 中说明。
所以渲染出的报告中，所有数字都来自诊断服务；文字的检查是关键词规则，限度见 grounding 的说明。
"""

from dataclasses import dataclass, field
import json
import re

from idam.agents.diagnosis_payload import (
    CHANNEL_ZH,
    STATUS_NORMAL,
    STATUS_WATCH,
    STATUS_ZH,
    diagnosis_payload,
    feature_label_zh,
    rules_payload,
    status_of,
)
from idam.agents.grounding import Facts, Finding, check_text, rounds_to
from idam.agents.jsonutil import to_json
from idam.bearing.diagnosis import FIELD_LABELS_ZH, REPORT_FIELDS, RISK_LEVEL_ZH, DiagnosisReport, DiagnosisSettings
from idam.bearing.metadata import FAILURE_LOCATION_ZH
from idam.llm import message_text

TEXT_FIELDS = ("summary", "basis", "actions")
REPORT_JSON_FIELDS = (*REPORT_FIELDS, "status", *TEXT_FIELDS)
TEXT_LABELS_ZH = {"summary": "结论", "basis": "判断依据", "actions": "处置建议"}
SOURCE_LLM, SOURCE_TEMPLATE = "llm", "template"
KIND_MISSING_LOCATION = "missing_location"

REPORT_SYSTEM_PROMPT = """你是轴承诊断智能体中撰写诊断报告的模块。输入是诊断服务对一个轴承截至某个快照的诊断数据（诊断报告的数据字段，JSON）。
只输出一个 JSON 对象，不要输出其他文字。字段固定为：
{"summary": "结论摘要，1~2 句", "basis": "判断依据说明，2~4 句", "actions": ["处置建议", "..."]}

要求：
1. 数字只能照抄输入中的数值，可以四舍五入（如 0.8734 写成 87.3%，12.3456 写成 12.3）；只有置信度、概率这类比例写成百分数。数字一律用阿拉伯数字。不要换算单位、相减求差、估算，不要写输入中没有的数字；时长只用分钟，不要写小时、天、周（处置建议里也不要写具体的时间、周期）。
2. triggered 为 false 时：说明设备正常（is_anomalous 为 true 时说明是偶发异常、尚未触发预测、继续观察）；不写任何失效部位名称（外圈、内圈、保持架、复合故障），不写剩余寿命，不写“停机”。
3. triggered 为 true 时：summary 写明失效部位、置信度、剩余寿命估计（rul_pred_min）与区间（分钟）、风险等级；basis 结合关键特征相对健康基线的倍数和命中的故障特征频率说明依据；possibly_harmonic_of 不为空时说明该峰可能只是 FTF 的倍频，仅凭包络谱分不清。只写 failure_location_zh 这一个失效部位名称，不要提其他失效部位（也不要写“不是某某”）。
4. 风险等级只写 risk_level_zh，不要复述其他风险等级的判断规则。处置建议按风险等级给出 2~3 条：低：继续监测；中：缩短巡检间隔、准备备件、安排计划停机检查；高：尽快停机检查或更换轴承。
5. 使用这些术语：轴承、快照、异常、失效部位、剩余寿命、健康基线、诊断报告；不要用“故障类型”“RUL 值”“报警”等说法。"""


@dataclass
class ReportDocument:
    """一份诊断报告。data 为 DiagnosisReport.to_dict()，数字与类别全部取自诊断服务。"""

    data: dict
    status: str
    summary: str
    basis: str
    actions: list[str]
    text_source: dict[str, str] = field(default_factory=dict)  # 文字字段 → llm / template
    notes: list[str] = field(default_factory=list)              # 渲染进报告的说明（不含具体数字与失效部位名称）
    # 被改正或拒绝的大模型输出，只供开发者排查（验收记录的 JSON），不在报告与诊断页中显示，也不在 to_dict() 中：
    # {"overridden": {字段: 大模型给出的值}, "rejected": {文字字段: {问题类别: [文字中的片段]}}}
    # 其中可能有失效部位取值或名称，未触发预测时也是
    corrections: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """固定字段的 JSON（REPORT_JSON_FIELDS），另附 text_source 与 notes；不含 corrections。"""
        return self.data | {
            "status": self.status, "summary": self.summary, "basis": self.basis, "actions": list(self.actions),
            "text_source": dict(self.text_source), "notes": list(self.notes),
        }


# ---------- 解析大模型输出 ----------

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def parse_report_json(text: str | None) -> dict | None:
    """从大模型输出中取出 JSON 对象：整段是 JSON、包在 ```json 代码块里、或前后有说明文字时取第一个 { 到最后一个 }。

    不是 JSON 对象时返回 None。
    """
    if not text or not text.strip():
        return None
    candidates = [text.strip(), *(m.strip() for m in _FENCE_RE.findall(text))]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start: end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


# ---------- 模板文字 ----------


def _features_text(report: DiagnosisReport) -> str:
    parts = [
        f"{feature_label_zh(f)} {c:.2f} 倍" for f, c in report.key_feature_changes.items() if c is not None
    ]
    return "、".join(parts) if parts else "无"


def _matches_text(report: DiagnosisReport) -> str:
    if not report.matched_fault_frequencies:
        return "包络谱未命中故障特征频率"
    parts = []
    for name, m in report.matched_fault_frequencies.items():
        text = f"{name}（理论 {m.theoretical_hz:.2f} Hz，实测 {m.measured_hz:.2f} Hz，峰值为参考水平的 {m.peak_ratio:.1f} 倍）"
        if m.possibly_harmonic_of:
            text += f"，可能只是 {m.possibly_harmonic_of} 的 {m.harmonic_order} 倍频"
        parts.append(text)
    return "包络谱命中 " + "、".join(parts)


def template_text(report: DiagnosisReport, settings: DiagnosisSettings = DiagnosisSettings()) -> dict:
    """不依赖大模型的 summary、basis、actions，数字全部取自 report。"""
    status = status_of(report)
    head = f"截至第 {report.snapshot_index} 个快照，{report.bearing_id}"
    score = f"异常分数 {report.anomaly_score:.4f}，阈值 {report.anomaly_threshold:.4f}"
    n = settings.n_consecutive
    if status == STATUS_NORMAL:
        return {
            "summary": f"{head}当前快照未判为异常（{score}），未触发预测，设备运行正常。",
            "basis": f"异常分数未超过阈值；只有连续 {n} 个异常快照才触发失效部位与剩余寿命预测。"
                     f"关键特征相对健康基线：{_features_text(report)}。",
            "actions": ["按计划巡检，继续回放监测振动数据。"],
        }
    if status == STATUS_WATCH:
        return {
            "summary": f"{head}当前快照判为异常（{score}），连续异常快照 {report.consecutive_anomalies} 个，"
                       f"不足触发所需的 {n} 个，属于偶发异常，暂按正常处理。",
            "basis": f"只有连续 {n} 个异常快照才触发失效部位与剩余寿命预测，偶发波动不作判断。"
                     f"关键特征相对健康基线：{_features_text(report)}。",
            "actions": ["关注接下来几个快照的异常分数。", f"出现连续 {n} 个异常快照时查看诊断报告中的失效部位与剩余寿命。"],
        }
    location = FAILURE_LOCATION_ZH[report.failure_location]
    risk = RISK_LEVEL_ZH[report.risk_level]
    actions = {
        "low": ["继续监测振动数据。"],
        "medium": ["缩短巡检间隔，持续跟踪异常分数与剩余寿命预测。", f"准备备件，安排计划停机检查{location}。"],
        "high": ["尽快安排停机检查并更换轴承。", "更换前密切监测振动，避免带病长时间运行。"],
    }[report.risk_level]
    return {
        "summary": f"{head}自第 {report.anomaly_start_index} 个快照起持续异常（{report.anomaly_duration_min} 分钟），"
                   f"已触发预测：失效部位判为{location}（置信度 {report.failure_location_confidence:.1%}），"
                   f"剩余寿命估计 {report.rul_pred_min:.1f} 分钟（区间 {report.rul_lower_min:.1f}~{report.rul_upper_min:.1f} 分钟），"
                   f"风险等级{risk}。",
        "basis": f"分类器判为{location}，置信度 {report.failure_location_confidence:.1%}；"
                 f"关键特征相对健康基线：{_features_text(report)}；{_matches_text(report)}。",
        "actions": actions,
    }


# ---------- 组装 ----------


def _decimals_of(value: float) -> int:
    text = repr(float(value))
    if "e" in text or "E" in text:
        return 12
    return min(len(text.split(".")[1]) if "." in text else 0, 12)


def _same_value(given, expected) -> bool:
    """大模型回填的标量是否与诊断服务一致（数字允许按其小数位数四舍五入）。"""
    if isinstance(expected, bool) or isinstance(given, bool):
        return given == expected
    if isinstance(expected, (int, float)) and isinstance(given, (int, float)):
        return rounds_to(given, _decimals_of(given), expected)
    return given == expected


def text_findings(name: str, text: str, report: DiagnosisReport, settings: DiagnosisSettings = DiagnosisSettings()) -> list[Finding]:
    """一个文字字段的问题（grounding.check_text，来源为诊断服务的输出与规则）；已触发时结论还必须写明失效部位。"""
    sources = [diagnosis_payload(report, settings), rules_payload(settings)]
    findings = check_text(text, sources, [Facts.of(report)])
    if report.triggered and name == "summary" and FAILURE_LOCATION_ZH[report.failure_location] not in text:
        findings.append(Finding(KIND_MISSING_LOCATION, "没有写明诊断服务给出的失效部位"))
    return findings


def build_report_document(
    report: DiagnosisReport,
    llm_output: str | None,
    settings: DiagnosisSettings = DiagnosisSettings(),
    note: str | None = None,
) -> ReportDocument:
    """由诊断服务的结果和大模型的原始输出组装诊断报告。llm_output 为 None 表示没有调用大模型（note 说明原因）。"""
    data = report.to_dict()
    template = template_text(report, settings)
    notes: list[str] = []
    parsed = None
    if llm_output is None:
        notes.append(note or "未调用大模型，文字部分由模板生成")
    else:
        parsed = parse_report_json(llm_output)
        if parsed is None:
            notes.append("大模型输出不是合法的 JSON 对象，文字部分改用模板")
    parsed = parsed or {}

    overridden = {
        name: parsed[name] for name in REPORT_FIELDS
        if name in parsed and not isinstance(data[name], dict) and not _same_value(parsed[name], data[name])
    }
    if overridden:
        labels = "、".join(f"“{FIELD_LABELS_ZH[name]}”" for name in overridden)
        notes.append(f"大模型给出的{labels}与诊断服务不一致，已按诊断服务填写")

    text: dict = {}
    source: dict[str, str] = {}
    rejected: dict[str, dict[str, list[str]]] = {}
    for name in TEXT_FIELDS:
        value = parsed.get(name)
        if name == "actions":
            if isinstance(value, str):
                value = [value]
            ok = isinstance(value, list) and value and all(isinstance(v, str) and v.strip() for v in value)
            value = [v.strip() for v in value] if ok else None
        else:
            value = value.strip() if isinstance(value, str) and value.strip() else None
        if value is None:
            if parsed:
                notes.append(f"大模型输出缺少“{TEXT_LABELS_ZH[name]}”，改用模板")
        else:
            findings = text_findings(name, "\n".join(value) if isinstance(value, list) else value, report, settings)
            if findings:
                # label 不含具体数字与失效部位名称，可以写进报告；片段只记入 corrections
                notes.append(f"大模型撰写的“{TEXT_LABELS_ZH[name]}”不可用（{'；'.join(f.label for f in findings)}），改用模板")
                rejected[name] = {f.kind: list(f.items) for f in findings}
                value = None
        text[name] = template[name] if value is None else value
        source[name] = SOURCE_TEMPLATE if value is None else SOURCE_LLM
    corrections = {k: v for k, v in (("overridden", overridden), ("rejected", rejected)) if v}
    return ReportDocument(
        data, status_of(report), text["summary"], text["basis"], list(text["actions"]), source, notes, corrections,
    )


def report_messages(report: DiagnosisReport, settings: DiagnosisSettings = DiagnosisSettings()) -> list:
    """生成诊断报告时发给大模型的消息：固定的系统提示 + 诊断数据 JSON。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    return [
        SystemMessage(REPORT_SYSTEM_PROMPT),
        HumanMessage("诊断数据（JSON）：\n" + to_json(diagnosis_payload(report, settings))),
    ]


def generate_report(report: DiagnosisReport, llm=None, settings: DiagnosisSettings = DiagnosisSettings()) -> ReportDocument:
    """调用大模型撰写文字字段并组装诊断报告。llm 为 None 时只用模板文字。

    调用失败时退回模板文字，notes 中只记录异常类型（异常信息可能含接口返回的内容，不写入报告）。
    """
    if llm is None:
        return build_report_document(report, None, settings, "未配置大模型，文字部分由模板生成")
    try:
        content = llm.invoke(report_messages(report, settings)).content
    except Exception as e:  # noqa: BLE001 网络、鉴权、限流等任何失败都退回模板
        return build_report_document(report, None, settings, f"大模型调用失败（{type(e).__name__}），文字部分由模板生成")
    return build_report_document(report, message_text(content), settings)


# ---------- 渲染 ----------


def _yes_no(value: bool) -> str:
    return "是" if value else "否"


def _fmt(value, spec: str, unit: str = "") -> str:
    return "—" if value is None else f"{value:{spec}}{unit}"


def render_report_markdown(doc: ReportDocument) -> str:
    """把诊断报告渲染成中文 Markdown，字段名取自 FIELD_LABELS_ZH。未触发预测时不出现失效部位与剩余寿命的值。"""
    d = doc.data
    L = FIELD_LABELS_ZH
    triggered = bool(d["triggered"])
    lines = [
        f"#### 诊断报告：{d['bearing_id']}，第 {d['snapshot_index']} 个快照",
        "",
        f"**状态**：{STATUS_ZH[doc.status]}　**{L['risk_level']}**：{RISK_LEVEL_ZH[d['risk_level']]}",
        "",
        f"**{TEXT_LABELS_ZH['summary']}**：{doc.summary}",
        "",
        "| 项目 | 值 |",
        "| :--- | :--- |",
        f"| {L['bearing_id']} | {d['bearing_id']} |",
        f"| {L['condition']} | {d['condition']} |",
        f"| {L['snapshot_index']} | {d['snapshot_index']} |",
        f"| {L['life_progress']} | {d['life_progress']:.1%} |",
        f"| {L['is_anomalous']} | {_yes_no(d['is_anomalous'])} |",
        f"| {L['anomaly_score']} | {d['anomaly_score']:.4f} |",
        f"| {L['anomaly_threshold']} | {d['anomaly_threshold']:.4f} |",
        f"| {L['consecutive_anomalies']} | {d['consecutive_anomalies']} |",
        f"| {L['triggered']} | {_yes_no(triggered)} |",
    ]
    if triggered:
        probabilities = d["failure_location_probabilities"] or {}
        lines += [
            f"| {L['anomaly_start_index']} | {d['anomaly_start_index']} |",
            f"| {L['anomaly_duration_min']} | {d['anomaly_duration_min']} |",
            f"| {L['failure_location']} | {FAILURE_LOCATION_ZH[d['failure_location']]} |",
            f"| {L['failure_location_confidence']} | {_fmt(d['failure_location_confidence'], '.1%')} |",
            f"| {L['failure_location_probabilities']} | "
            + "、".join(f"{FAILURE_LOCATION_ZH[c]} {p:.1%}" for c, p in probabilities.items()) + " |",
            f"| {L['rul_norm_pred']} | {_fmt(d['rul_norm_pred'], '.3f')} |",
            f"| {L['rul_pred_min']} | {_fmt(d['rul_pred_min'], '.1f')} |",
            f"| {L['rul_lower_min']} | {_fmt(d['rul_lower_min'], '.1f')} |",
            f"| {L['rul_upper_min']} | {_fmt(d['rul_upper_min'], '.1f')} |",
        ]
    else:
        lines.append("| 预测 | 未触发，不给出失效部位与剩余寿命 |")
    lines += [f"| {L['risk_level']} | {RISK_LEVEL_ZH[d['risk_level']]} |", ""]

    lines += [f"**{L['key_feature_changes']}**", "", "| 特征 | 倍数 |", "| :--- | :---: |"]
    lines += [f"| {feature_label_zh(f)}（{f}） | {_fmt(c, '.2f')} |" for f, c in d["key_feature_changes"].items()]
    lines.append("")

    lines += [f"**{L['matched_fault_frequencies']}**", ""]
    matches = d["matched_fault_frequencies"]
    if matches:
        lines += ["| 名称 | 理论频率 (Hz) | 实测频率 (Hz) | 峰值 / 参考水平 | 通道 | 说明 |", "| :--- | :---: | :---: | :---: | :---: | :--- |"]
        for name, m in matches.items():
            remark = f"可能只是 {m['possibly_harmonic_of']} 的 {m['harmonic_order']} 倍频" if m.get("possibly_harmonic_of") else "—"
            lines.append(
                f"| {name} | {m['theoretical_hz']:.2f} | {m['measured_hz']:.2f} | {m['peak_ratio']:.1f} | "
                f"{CHANNEL_ZH.get(m['channel'], m['channel'])} | {remark} |"
            )
    else:
        lines.append("无")
    lines += ["", f"**{TEXT_LABELS_ZH['basis']}**：{doc.basis}", "", f"**{TEXT_LABELS_ZH['actions']}**：", ""]
    lines += [f"- {a}" for a in doc.actions]
    by_llm = [TEXT_LABELS_ZH[k] for k, v in doc.text_source.items() if v == SOURCE_LLM]
    if len(by_llm) == len(TEXT_FIELDS):
        origin = "文字由大模型撰写"
    elif by_llm:
        origin = f"文字中{'、'.join(by_llm)}由大模型撰写，其余由模板生成"
    else:
        origin = "文字由模板生成"
    lines += ["", f"> 数字与类别字段取自诊断服务；{origin}。"]
    lines += [f"> 注：{n}" for n in doc.notes]
    return "\n".join(lines)
