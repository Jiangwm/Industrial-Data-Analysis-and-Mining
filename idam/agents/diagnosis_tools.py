"""诊断智能体的工具：包装诊断服务（idam.bearing.diagnosis.DiagnosisService），返回 JSON 字符串。

工具（名称 → 诊断服务接口）：
    diagnose_bearing     DiagnosisService.diagnose       诊断报告的数据字段（不含寿命进度，见 diagnosis_payload）
    get_anomaly_curve    DiagnosisService.anomaly_curve  异常分数曲线的摘要与最近若干快照
    get_evidence         DiagnosisService.evidence       关键特征与包络谱依据
    list_test_bearings   —                                可诊断的测试轴承与当前回放状态

不传 bearing_id、snapshot_index 时取当前回放状态（ReplayContext，由诊断页或验收脚本更新）。当前轴承的快照序号
不能超过回放进度：回放模拟实时读取，智能体看不到之后的快照。查询其他测试轴承时须给出快照序号。
输入不合法或缺少数据、模型时返回 {"error": "..."}，由智能体转告用户，不抛出异常。错误信息不含总寿命
（超出回放进度时只给出回放到的快照序号）。
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import pandas as pd
from pydantic import BaseModel, Field

from idam.agents.diagnosis_payload import curve_payload, diagnosis_payload, evidence_payload
from idam.agents.jsonutil import to_json
from idam.bearing.diagnosis import DiagnosisReport, DiagnosisSettings, SnapshotEvidence
from idam.bearing.metadata import BEARINGS

MAX_RECENT = 50
TOOL_DIAGNOSE, TOOL_CURVE, TOOL_EVIDENCE, TOOL_LIST = "diagnose_bearing", "get_anomaly_curve", "get_evidence", "list_test_bearings"


@dataclass
class ReplayContext:
    """一段对话的当前回放状态：回放到的轴承与快照序号（快照 1 ~ snapshot_index 已“读取”）。"""

    bearing_id: str
    snapshot_index: int


class DiagnosisServiceLike(Protocol):
    settings: DiagnosisSettings

    def diagnose(self, bearing_id: str, snapshot_index: int) -> DiagnosisReport: ...

    def anomaly_curve(self, bearing_id: str, snapshot_index: int) -> pd.DataFrame: ...

    def evidence(self, bearing_id: str, snapshot_index: int) -> SnapshotEvidence: ...


class ToolInputError(ValueError):
    """工具参数不合法（未知轴承、超出回放进度等）。"""


class SnapshotArgs(BaseModel):
    bearing_id: str | None = Field(None, description="测试轴承编号，如 Bearing1_3；不填时为当前回放的轴承")
    snapshot_index: int | None = Field(
        None, description="快照序号（从 1 起，每分钟一个快照）；不填时为当前回放到的快照。当前轴承不能超过回放进度",
    )


class CurveArgs(SnapshotArgs):
    recent: int = Field(10, description=f"返回最近多少个快照的逐点异常分数（1~{MAX_RECENT}）")


class DiagnosisToolkit:
    """诊断智能体的工具集。service 为 DiagnosisService（测试中可换成假服务），bearings 为可诊断的测试轴承。"""

    def __init__(self, service: DiagnosisServiceLike, context: ReplayContext, bearings: Sequence[str], split: str | None = None):
        self.service = service
        self.context = context
        self.bearings = tuple(bearings)
        self.split = split

    # ---------- 参数 ----------

    def resolve(self, bearing_id: str | None = None, snapshot_index: int | None = None) -> tuple[str, int]:
        """补全默认值并检查范围，返回 (轴承编号, 快照序号)。"""
        bearing_id = (bearing_id or self.context.bearing_id).strip()
        if bearing_id not in self.bearings:
            raise ToolInputError(f"{bearing_id} 不是可诊断的测试轴承，可选：{', '.join(self.bearings)}")
        current = bearing_id == self.context.bearing_id
        if snapshot_index is None:
            if not current:
                raise ToolInputError(f"{bearing_id} 不是当前回放的轴承，请给出快照序号 snapshot_index")
            snapshot_index = self.context.snapshot_index
        snapshot_index = int(snapshot_index)
        if snapshot_index < 1:
            raise ToolInputError(f"快照序号应从 1 起，实际为 {snapshot_index}")
        if current and snapshot_index > self.context.snapshot_index:
            k = self.context.snapshot_index
            raise ToolInputError(
                f"{bearing_id} 当前只回放到第 {k} 个快照，快照序号应在 1 ~ {k} 之间，不能查询之后的第 {snapshot_index} 个快照"
            )
        if snapshot_index > BEARINGS[bearing_id].lifetime_min:  # 只说这个快照不存在，不给出总寿命
            raise ToolInputError(f"{bearing_id} 没有第 {snapshot_index} 个快照")
        return bearing_id, snapshot_index

    @staticmethod
    def _call(build) -> str:
        """build() 的结果写成 JSON；出错时返回 {"error": ...}。

        参数不合法、缺少文件时给出原因；诊断服务的其他错误只给出异常类型：它们的信息可能含总寿命与快照数
        （如“应有 1.csv ~ 158.csv 共 158 个快照”），不能交给大模型。
        """
        try:
            return to_json(build())
        except (ToolInputError, FileNotFoundError) as e:
            return to_json({"error": str(e)})
        except (KeyError, ValueError, TypeError) as e:
            return to_json({"error": f"诊断服务出错（{type(e).__name__}），请检查数据与模型文件是否与配置一致"})

    # ---------- 工具 ----------

    def diagnose(self, bearing_id: str | None = None, snapshot_index: int | None = None) -> str:
        def build():
            b, k = self.resolve(bearing_id, snapshot_index)
            return diagnosis_payload(self.service.diagnose(b, k), self.service.settings)
        return self._call(build)

    def anomaly_curve(self, bearing_id: str | None = None, snapshot_index: int | None = None, recent: int = 10) -> str:
        def build():
            b, k = self.resolve(bearing_id, snapshot_index)
            n = min(max(int(recent), 1), MAX_RECENT)
            return {"bearing_id": b} | curve_payload(self.service.anomaly_curve(b, k), self.service.settings, n)
        return self._call(build)

    def evidence(self, bearing_id: str | None = None, snapshot_index: int | None = None) -> str:
        def build():
            b, k = self.resolve(bearing_id, snapshot_index)
            return evidence_payload(self.service.evidence(b, k))
        return self._call(build)

    def list_bearings(self) -> str:
        def build():
            return {
                "split": self.split,
                "test_bearings": [
                    {"bearing_id": b, "condition": BEARINGS[b].condition, "is_current": b == self.context.bearing_id}
                    for b in self.bearings
                ],
                "current": {"bearing_id": self.context.bearing_id, "snapshot_index": self.context.snapshot_index},
            }
        return self._call(build)

    def tools(self) -> list:
        """LangChain 工具列表，供 create_agent 使用。"""
        from langchain_core.tools import StructuredTool

        return [
            StructuredTool.from_function(
                self.diagnose, name=TOOL_DIAGNOSE, args_schema=SnapshotArgs,
                description=(
                    "诊断测试轴承截至某个快照的状态，返回诊断报告的数据字段（不含寿命进度）：是否异常、异常分数与阈值、"
                    "连续异常快照数、是否已触发预测、异常起始快照与持续时间、失效部位与置信度、剩余寿命估计与区间（分钟）、"
                    "关键特征相对健康基线的倍数、命中的故障特征频率、风险等级，以及判断规则。未触发时不给出失效部位与剩余寿命。"
                ),
            ),
            StructuredTool.from_function(
                self.anomaly_curve, name=TOOL_CURVE, args_schema=CurveArgs,
                description=(
                    "获取测试轴承从第 1 个快照到某个快照的异常分数曲线：阈值、异常快照数、第一个异常快照、"
                    "最高分数及其快照、每次触发与复位的快照，以及最近若干快照的逐点异常分数。"
                ),
            ),
            StructuredTool.from_function(
                self.evidence, name=TOOL_EVIDENCE, args_schema=SnapshotArgs,
                description=(
                    "查询测试轴承某个快照的诊断依据：关键特征的当前值、健康基线与倍数，以及包络谱在 FTF、BPFO、BPFI、BSF "
                    "1、2 倍频处的峰值（理论频率、实测频率、峰值倍数、通道）和命中的故障特征频率。"
                ),
            ),
            StructuredTool.from_function(
                self.list_bearings, name=TOOL_LIST,
                description="列出可诊断的测试轴承（编号、工况）与当前回放状态（轴承与快照序号）。",
            ),
        ]
