"""质检数据库：SQLAlchemy 管理的 SQLite 表（检测记录、缺陷预警）与写、只读两种连接。

表结构（列名用英文，中文含义见 RECORD_COLUMNS_ZH、WARNING_COLUMNS_ZH）：
    inspection_records（检测记录）：id, piece_id, machine_id, timestamp, image_id, defect_class, confidence, x1, y1, x2, y2
    defect_warnings（缺陷预警）：id, machine_id, defect_class, triggered_at, streak_length, first_piece_id, last_piece_id,
                                cause_summary

一件（一张图片）检出几个框就写几条检测记录，同一件的记录 piece_id 相同；未检出缺陷时写一条 defect_class、confidence
与坐标都为 NULL 的记录，保证每一件都在表中。

数据库位置为文件路径，或 ":memory:"（测试用）。":memory:" 换成一个命名的共享缓存内存库，写连接与只读连接看到同一份
数据，写引擎用 StaticPool 一直保持一个连接，内存库随它存在。

只读连接（readonly_engine）有三层限制：
1. 文件库以 SQLite URI 的 mode=ro 打开（内存库没有这一层）；
2. PRAGMA query_only = ON；
3. SQLite 授权回调只允许 SELECT、读表、函数与只读 PRAGMA，INSERT、UPDATE、DELETE、建表删表、ATTACH 和改写 PRAGMA
   （如 query_only = OFF）在编译 SQL 时即被拒绝。
所以文件库有三层，内存库（只在测试中使用）只有后两层。后两层设在连接上，持有底层 sqlite3 连接的 Python 代码可以撤掉
（set_authorizer(None)）；查询层（QualityQueries）因此不公开引擎，只提供固定的查询方法，见 idam.neu.quality.queries。
"""

from datetime import datetime
from pathlib import Path
import sqlite3
import uuid

from sqlalchemy import CheckConstraint, DateTime, Engine, Float, Integer, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import NullPool, StaticPool

from idam.neu.metadata import CLASS_NAMES

MEMORY = ":memory:"


class Base(DeclarativeBase):
    pass


_CLASS_LIST = ", ".join(f"'{name}'" for name in CLASS_NAMES)


class InspectionRecord(Base):
    """检测记录：一个检出框一行；未检出缺陷的一件写一行，缺陷类别、置信度与坐标为 NULL。"""

    __tablename__ = "inspection_records"
    __table_args__ = (CheckConstraint(f"defect_class IS NULL OR defect_class IN ({_CLASS_LIST})", name="known_defect_class"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    piece_id: Mapped[int] = mapped_column(Integer, index=True)
    machine_id: Mapped[int] = mapped_column(Integer, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    image_id: Mapped[str] = mapped_column(String(64))
    defect_class: Mapped[str | None] = mapped_column(String(32))
    confidence: Mapped[float | None] = mapped_column(Float)
    x1: Mapped[float | None] = mapped_column(Float)
    y1: Mapped[float | None] = mapped_column(Float)
    x2: Mapped[float | None] = mapped_column(Float)
    y2: Mapped[float | None] = mapped_column(Float)


class DefectWarning(Base):
    """缺陷预警：同一机台连续 warning_streak 件的主缺陷为同一缺陷类别时写一行，连续段延长时更新连续件数与末件件号。"""

    __tablename__ = "defect_warnings"
    __table_args__ = (CheckConstraint(f"defect_class IN ({_CLASS_LIST})", name="known_defect_class"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[int] = mapped_column(Integer, index=True)
    defect_class: Mapped[str] = mapped_column(String(32))
    triggered_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    streak_length: Mapped[int] = mapped_column(Integer)
    first_piece_id: Mapped[int] = mapped_column(Integer)
    last_piece_id: Mapped[int] = mapped_column(Integer)
    cause_summary: Mapped[str | None] = mapped_column(Text)


RECORD_COLUMNS_ZH = {
    "id": "检测记录 id",
    "piece_id": "件号（同一件的多条检测记录相同）",
    "machine_id": "机台编号",
    "timestamp": "时间戳",
    "image_id": "图片编号",
    "defect_class": "缺陷类别（未检出缺陷时为空）",
    "confidence": "置信度",
    "x1": "位置框左上角 x（像素）",
    "y1": "位置框左上角 y（像素）",
    "x2": "位置框右下角 x（像素）",
    "y2": "位置框右下角 y（像素）",
}
WARNING_COLUMNS_ZH = {
    "id": "缺陷预警 id",
    "machine_id": "机台编号",
    "defect_class": "缺陷类别",
    "triggered_at": "触发时间",
    "streak_length": "连续件数",
    "first_piece_id": "连续段首件件号",
    "last_piece_id": "连续段末件件号",
    "cause_summary": "关联工艺原因摘要",
}

_READ_ACTIONS = frozenset({
    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE,
    sqlite3.SQLITE_TRANSACTION,
})


def _read_only_authorizer(action: int, arg1, arg2, db_name, source) -> int:
    """只允许读：SELECT、读列、函数、事务语句，以及不带值的 PRAGMA（读取设置）。"""
    if action in _READ_ACTIONS or (action == sqlite3.SQLITE_PRAGMA and arg2 is None):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class SqliteDatabase:
    """质检数据库的位置：SQLite 文件路径，或 ":memory:"（命名的共享缓存内存库）。"""

    def __init__(self, location: str | Path = MEMORY):
        if str(location) == MEMORY:
            self.path: Path | None = None
            self._memory_uri = f"file:idam_quality_{uuid.uuid4().hex}?mode=memory&cache=shared"
        else:
            self.path = Path(location).resolve()
            self._memory_uri = None

    @property
    def is_memory(self) -> bool:
        return self.path is None

    def __repr__(self) -> str:
        return f"SqliteDatabase({MEMORY if self.is_memory else str(self.path)!r})"

    def writer_engine(self) -> Engine:
        """可写引擎（质检服务写检测记录与缺陷预警用）。文件库所在目录不存在时创建。"""
        if self.is_memory:
            uri = self._memory_uri
            return create_engine("sqlite://", poolclass=StaticPool,
                                 creator=lambda: sqlite3.connect(uri, uri=True, check_same_thread=False))
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        return create_engine("sqlite://", poolclass=NullPool,
                             creator=lambda: sqlite3.connect(str(path), check_same_thread=False))

    def readonly_engine(self) -> Engine:
        """只读引擎，三层限制见模块说明。文件库不存在时报 FileNotFoundError（mode=ro 不会新建文件）。"""
        if self.is_memory:
            uri = self._memory_uri
        else:
            if not self.path.is_file():
                raise FileNotFoundError(f"找不到质检数据库 {self.path}，请先运行 python -m idam.neu.quality run")
            uri = f"{self.path.as_uri()}?mode=ro"

        def connect() -> sqlite3.Connection:
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.execute("PRAGMA query_only = ON")
            conn.set_authorizer(_read_only_authorizer)
            return conn

        return create_engine("sqlite://", poolclass=NullPool, creator=connect)


def is_query_only(engine: Engine) -> bool:
    """engine 的连接是否为只读（PRAGMA query_only 已打开）。"""
    with engine.connect() as conn:
        return bool(conn.execute(text("PRAGMA query_only")).scalar())
