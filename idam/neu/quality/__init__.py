"""质检服务（测试切入点 S3）：检测器接口、检测记录与缺陷预警表、预警规则、只读查询与产线模拟器，不涉及大模型。

质检智能体（工单 #15）使用的接口：
    service = QualityService.from_config(load_config("configs/neu.toml"), detector, cause_lookup=...)
    service.process_next_batch().to_dict()          # 处理下一批图片：每件的主缺陷、新发出与延长的缺陷预警、进度
    service.progress()                              # 已处理、剩余件数与下一件的时间
    service.queries.defect_counts(machine_id=None, start=None, end=None)
    service.queries.machine_trend(machine_id, bucket_size=10, last_buckets=6)
    service.queries.recent_warnings(limit=10, machine_id=None)
    service.queries.list_records(machine_id=None, defect_class=None, start=None, end=None, limit=20)
    service.queries.machine_summary()               # 看板
service.queries 用独立的只读连接，只有 SELECT 查询，返回可直接写成 JSON 的 dict。
测试中用 ScriptedDetector（idam.neu.detector）与 ":memory:" 数据库。命令行见 idam.neu.quality.cli
（python -m idam.neu.quality run / summary）。
"""

from idam.neu.detector import DetectedBox, Detector, ScriptedDetector, YoloDetector
from idam.neu.quality.db import (
    RECORD_COLUMNS_ZH,
    WARNING_COLUMNS_ZH,
    Base,
    DefectWarning,
    InspectionRecord,
    SqliteDatabase,
)
from idam.neu.quality.line import (
    DefectInjection,
    LineSettings,
    Piece,
    ProductionLine,
    line_images,
    schedule,
    second_half_from,
)
from idam.neu.quality.queries import NO_DEFECT, QUERY_TOOLS, QualityQueries, parse_time, resolve_defect_class
from idam.neu.quality.service import (
    BatchResult,
    CauseLookup,
    PieceResult,
    QualityService,
    QualitySettings,
    WarningInfo,
    evaluate_warning,
)

__all__ = [
    "DetectedBox", "Detector", "ScriptedDetector", "YoloDetector",
    "RECORD_COLUMNS_ZH", "WARNING_COLUMNS_ZH", "Base", "DefectWarning", "InspectionRecord", "SqliteDatabase",
    "DefectInjection", "LineSettings", "Piece", "ProductionLine", "line_images", "schedule", "second_half_from",
    "NO_DEFECT", "QUERY_TOOLS", "QualityQueries", "parse_time", "resolve_defect_class",
    "BatchResult", "CauseLookup", "PieceResult", "QualityService", "QualitySettings", "WarningInfo", "evaluate_warning",
]
