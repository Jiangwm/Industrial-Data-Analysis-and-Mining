"""S3 质检服务：检测记录的写入、缺陷预警规则与续跑。桩检测器 + 内存 SQLite（续跑用临时文件），不用 GPU 与数据集。"""

from datetime import datetime
import json
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from idam.neu.metadata import CLASS_NAMES
from idam.neu.quality import (
    Base,
    InspectionRecord,
    LineSettings,
    ProductionLine,
    QualityService,
    QualitySettings,
    SqliteDatabase,
    evaluate_warning,
)

SCRATCHES, INCLUSION, PATCHES = "scratches", "inclusion", "patches"


# ---------- 检测记录 ----------


def test_image_with_several_boxes_writes_one_record_per_box(plant):
    p = plant()

    result = p.produce((2, [(SCRATCHES, 0.6, 1.5, 2.5, 30.0, 190.0), (INCLUSION, 0.8, 100.0, 50.0, 140.0, 80.0)]))

    listed = p.queries.list_records()
    assert listed["total"] == 2
    records = listed["records"]
    assert {r["piece_id"] for r in records} == {1} and {r["machine_id"] for r in records} == {2}
    assert [(r["defect_class"], r["confidence"], r["box"]) for r in records] == [
        (INCLUSION, 0.8, [100.0, 50.0, 140.0, 80.0]), (SCRATCHES, 0.6, [1.5, 2.5, 30.0, 190.0])]
    assert {r["image_id"] for r in records} == {"img_1"} and {r["timestamp"] for r in records} == {p.time(1)}
    # 一件只算一件，主缺陷为置信度最高的框
    piece = result.pieces[0]
    assert (piece.n_boxes, piece.main_defect, piece.main_confidence, piece.defect_classes) == (
        2, INCLUSION, 0.8, (INCLUSION, SCRATCHES))
    assert p.queries.defect_counts()["n_pieces"] == 1


def test_image_without_defect_writes_one_record_with_empty_defect_class(plant):
    p = plant()

    result = p.produce((1, SCRATCHES), (1, None), (1, [(PATCHES, 0.7)]))

    records = p.queries.list_records(defect_class="none")["records"]
    assert len(records) == 1
    assert records[0] | {"record_id": None} == {
        "record_id": None, "piece_id": 2, "machine_id": 1, "timestamp": p.time(2), "image_id": "img_2",
        "defect_class": None, "defect_class_zh": None, "confidence": None, "box": None,
    }
    assert result.pieces[1].to_dict()["main_defect"] is None and result.pieces[1].n_boxes == 0
    # 件数连续：3 件都在表中，件序号 1、2、3
    pieces = p.queries.pieces(machine_id=1)
    assert [(x["piece_id"], x["machine_seq"], x["main_defect"]) for x in pieces] == [
        (1, 1, SCRATCHES), (2, 2, None), (3, 3, PATCHES)]
    counts = p.queries.defect_counts()
    assert (counts["n_pieces"], counts["n_pieces_without_defect"], counts["n_boxes"]) == (3, 1, 2)


def test_batch_result_is_json_ready(plant):
    p = plant()

    result = p.produce((1, SCRATCHES), (1, SCRATCHES), (1, SCRATCHES)).to_dict()

    assert result["n_pieces"] == 3 and result["processed"] == 3 and result["total"] is None
    assert result["pieces"][0] == {
        "piece_id": 1, "machine_id": 1, "machine_seq": 1, "timestamp": p.time(1), "image_id": "img_1", "n_boxes": 1,
        "main_defect": SCRATCHES, "main_confidence": 0.9, "defect_classes": [SCRATCHES], "main_defect_zh": "划痕",
    }
    assert result["pieces"][0] == p.queries.pieces()[0]   # 与查询层的每件结果同一来源
    warning = result["new_warnings"][0]
    assert warning["defect_class_zh"] == "划痕" and warning["triggered_at"] == p.time(3)
    json.dumps(result, allow_nan=False)  # 只含 JSON 原生类型


def test_detector_failure_writes_nothing_and_does_not_advance_the_line(scripted_detector, piece, box):
    class Failing(scripted_detector):
        def detect(self, image):
            if Path(image).stem == "img_2":
                raise RuntimeError("相机掉线")
            return super().detect(image)

    line = ProductionLine([piece(1), piece(2)])
    with QualityService(Failing(default=[box(SCRATCHES)]), ":memory:", line) as service:
        with pytest.raises(RuntimeError, match="相机掉线"):
            service.process_next_batch(2)

        assert service.queries.defect_counts()["n_pieces"] == 0 and line.position == 0


def test_pieces_already_recorded_are_rejected(plant):
    p = plant()
    first = p.piece(1, SCRATCHES)
    p.service.process_pieces([first])

    with pytest.raises(ValueError, match="件号 1"):
        p.service.process_pieces([p.piece(1, INCLUSION), first])

    assert p.queries.list_records()["total"] == 1


def test_piece_earlier_than_the_latest_record_of_its_machine_is_rejected(plant, piece):
    p = plant()
    p.produce((1, SCRATCHES), (1, SCRATCHES))          # 08:01、08:02
    late = piece(3, machine_id=1, machine_seq=3, minutes=1.5)   # 08:01:30，早于 1 号机台已有的第 2 件

    with pytest.raises(ValueError, match="1 号机台的件号 3.*不晚于.*件号 2"):
        p.service.process_pieces([late])

    assert p.queries.defect_counts()["n_pieces"] == 2 and p.detector.calls == ["img_1", "img_2"]   # 没有检测、没有写入
    other = piece(4, machine_id=2, machine_seq=1, minutes=1.5)   # 其他机台不受影响
    assert p.service.process_pieces([other]).processed == 3


# ---------- 缺陷预警 ----------


def test_three_consecutive_pieces_with_the_same_main_defect_trigger_one_warning(plant):
    p = plant()

    first = p.produce((1, SCRATCHES), (1, SCRATCHES))
    third = p.produce((1, SCRATCHES))

    assert first.new_warnings == ()
    (warning,) = third.new_warnings
    assert (warning.machine_id, warning.defect_class, warning.streak_length) == (1, SCRATCHES, 3)
    assert (warning.first_piece_id, warning.last_piece_id, warning.triggered_at) == (1, 3, datetime(2026, 12, 28, 8, 3))
    assert warning.cause_summary is None
    assert p.queries.recent_warnings()["total"] == 1


def test_streak_counts_back_from_the_piece_being_evaluated(piece):
    """连续段从被判断的那一件往回数，与数据库中是否已有更晚的件无关。"""
    engine = SqliteDatabase().writer_engine()
    Base.metadata.create_all(engine)
    pieces = [piece(n) for n in range(1, 6)]
    mains = [SCRATCHES, SCRATCHES, SCRATCHES, INCLUSION, None]   # 第 4 件夹杂、第 5 件未检出，都已在库中
    try:
        with Session(engine) as session:
            session.add_all(InspectionRecord(piece_id=x.piece_id, machine_id=x.machine_id, timestamp=x.timestamp,
                                             image_id=x.image_id, defect_class=main,
                                             confidence=None if main is None else 0.9)
                            for x, main in zip(pieces, mains))
            session.flush()

            kind, warning = evaluate_warning(session, pieces[2], warning_streak=3)
            assert kind == "new"
            assert (warning.defect_class, warning.first_piece_id, warning.last_piece_id, warning.streak_length,
                    warning.triggered_at) == (SCRATCHES, 1, 3, 3, pieces[2].timestamp)
            assert evaluate_warning(session, pieces[1], warning_streak=3) is None   # 到第 2 件只有 2 件
            assert evaluate_warning(session, pieces[3], warning_streak=1)[1].defect_class == INCLUSION
            assert evaluate_warning(session, pieces[4], warning_streak=1) is None   # 未检出缺陷
    finally:
        engine.dispose()


def test_longer_streak_updates_the_open_warning_instead_of_triggering_again(plant):
    p = plant()
    p.produce((1, SCRATCHES), (1, SCRATCHES), (1, SCRATCHES))

    result = p.produce((1, SCRATCHES), (1, SCRATCHES))

    assert result.new_warnings == ()
    (updated,) = result.updated_warnings   # 一批中延长两次，只报告最终状态
    assert (updated.streak_length, updated.first_piece_id, updated.last_piece_id) == (5, 1, 5)
    warnings = p.queries.recent_warnings()
    assert warnings["total"] == 1
    assert warnings["warnings"][0] | {"warning_id": None} == {
        "warning_id": None, "machine_id": 1, "defect_class": SCRATCHES, "defect_class_zh": "划痕",
        "triggered_at": p.time(3), "streak_length": 5, "first_piece_id": 1, "last_piece_id": 5,
        "last_piece_time": p.time(5), "ongoing": True, "cause_summary": None,
    }


def test_warning_triggers_again_only_after_a_different_main_defect_breaks_the_streak(plant):
    p = plant()
    p.produce((1, SCRATCHES), (1, SCRATCHES), (1, SCRATCHES), (1, SCRATCHES))

    p.produce((1, INCLUSION), (1, SCRATCHES), (1, SCRATCHES))
    assert p.queries.recent_warnings()["total"] == 1   # 中断后只有 2 件，不触发

    result = p.produce((1, SCRATCHES))
    (warning,) = result.new_warnings
    assert (warning.first_piece_id, warning.streak_length, warning.triggered_at) == (6, 3, datetime(2026, 12, 28, 8, 8))
    old = p.queries.recent_warnings()["warnings"][1]
    assert (old["streak_length"], old["last_piece_id"], old["ongoing"]) == (4, 4, False)


def test_piece_without_defect_breaks_the_streak(plant):
    p = plant()

    p.produce((1, SCRATCHES), (1, SCRATCHES), (1, None), (1, SCRATCHES), (1, SCRATCHES))
    assert p.queries.recent_warnings()["total"] == 0

    (warning,) = p.produce((1, SCRATCHES)).new_warnings
    assert warning.first_piece_id == 4 and warning.streak_length == 3


def test_pieces_of_other_machines_do_not_break_the_streak(plant):
    p = plant()

    result = p.produce((1, SCRATCHES), (2, INCLUSION), (1, SCRATCHES), (2, None), (3, SCRATCHES), (1, SCRATCHES))

    (warning,) = result.new_warnings
    assert (warning.machine_id, warning.first_piece_id, warning.last_piece_id) == (1, 1, 6)
    assert p.queries.recent_warnings(machine_id=2)["total"] == 0


def test_each_machine_has_its_own_streak(plant):
    p = plant()

    result = p.produce((1, SCRATCHES), (2, SCRATCHES), (1, SCRATCHES), (2, SCRATCHES), (2, SCRATCHES), (1, SCRATCHES))

    assert [(w.machine_id, w.last_piece_id) for w in result.new_warnings] == [(2, 5), (1, 6)]


def test_main_defect_is_the_most_confident_box(plant):
    p = plant()

    # 第 2 件的主缺陷是夹杂（0.9），划痕框（0.5）不延续划痕的连续段
    p.produce((1, SCRATCHES), (1, [(SCRATCHES, 0.5), (INCLUSION, 0.9)]), (1, SCRATCHES))
    assert p.queries.recent_warnings()["total"] == 0

    result = p.produce((1, [(SCRATCHES, 0.3), (INCLUSION, 0.8)]), (1, [(INCLUSION, 0.7), (SCRATCHES, 0.6)]),
                       (1, INCLUSION))
    assert [(w.defect_class, w.first_piece_id) for w in result.new_warnings] == [(INCLUSION, 4)]


def test_cause_lookup_fills_the_cause_summary_once_per_warning(plant):
    calls = []

    def lookup(defect_class):
        calls.append(defect_class)
        return {SCRATCHES: "轧辊表面有硬质异物，检查导卫与辊面"}.get(defect_class)

    p = plant(cause_lookup=lookup)
    p.produce((1, SCRATCHES), (1, SCRATCHES), (1, SCRATCHES), (1, SCRATCHES), (2, PATCHES), (2, PATCHES), (2, PATCHES))

    assert calls == [SCRATCHES, PATCHES]
    warnings = {w["defect_class"]: w for w in p.queries.recent_warnings()["warnings"]}
    assert warnings[SCRATCHES]["cause_summary"] == "轧辊表面有硬质异物，检查导卫与辊面"
    assert warnings[PATCHES]["cause_summary"] is None


def test_warning_streak_and_batch_size_are_configured_by_the_settings(plant):
    p = plant(warning_streak=2)

    result = p.produce((1, SCRATCHES), (1, SCRATCHES))

    assert [w.streak_length for w in result.new_warnings] == [2]
    assert "连续 2 件" in p.queries.recent_warnings()["rule"]
    assert p.service.progress()["warning_streak"] == 2
    with pytest.raises(ValueError, match="warning_streak"):
        QualitySettings(warning_streak=0)
    with pytest.raises(ValueError, match="batch_size"):
        QualitySettings(batch_size=0)


# ---------- 产线与续跑 ----------


def synthetic_line(n_per_class=4, seed=1, injection=None) -> ProductionLine:
    images = pd.DataFrame([
        {"image_id": f"{name}_{i}", "defect_class": name, "det_image": f"IMAGES/{name}_{i}.jpg"}
        for name in CLASS_NAMES for i in range(1, n_per_class + 1)
    ])
    return ProductionLine.from_images(images, LineSettings(n_machines=3, seed=seed, injection=injection,
                                                           start_time=datetime(2026, 12, 28, 8), interval_s=30))


def by_truth(line: ProductionLine):
    return ((p.image_id, p.true_class) for p in line.pieces)


def test_next_batch_processes_the_line_in_order_until_done(truth_detector):
    line = synthetic_line()
    with QualityService(truth_detector(by_truth(line)), ":memory:", line, QualitySettings(batch_size=5)) as service:
        assert service.progress() == {"processed": 0, "total": 24, "remaining": 24, "next_time": "2026-12-28 08:00:00",
                                      "warning_streak": 3}
        sizes, ids = [], []
        while not line.done:
            result = service.process_next_batch()
            sizes.append(len(result.pieces))
            ids += [x.piece_id for x in result.pieces]
        assert sizes == [5, 5, 5, 5, 4] and ids == list(range(1, 25))
        assert (result.processed, result.remaining, result.done) == (24, 0, True)
        assert service.process_next_batch().pieces == ()
        # 时间戳由产线给出：3 个机台同时生产，每轮 30 s
        records = service.queries.pieces()
        assert {(r["piece_id"], r["timestamp"]) for r in records if r["piece_id"] in (1, 3, 4)} == {
            (1, "2026-12-28 08:00:00"), (3, "2026-12-28 08:00:00"), (4, "2026-12-28 08:00:30")}
        assert service.progress()["next_time"] is None
        with pytest.raises(ValueError, match="每批件数"):
            service.process_next_batch(0)


def test_service_resumes_from_an_existing_database_with_the_streak_state(tmp_path, scripted_detector, piece, box):
    db = tmp_path / "quality.db"
    pieces = [piece(n) for n in range(1, 7)]
    detector = scripted_detector(default=[box(SCRATCHES)])
    settings = QualitySettings(batch_size=2)

    with QualityService(detector, db, ProductionLine(pieces), settings) as service:
        service.process_next_batch()
        service.process_next_batch()   # 第 3 件触发

    line = ProductionLine(pieces)
    with QualityService(detector, db, line, settings) as service:
        assert line.position == 4   # 从第 5 件续跑
        result = service.process_next_batch()
        assert result.new_warnings == ()   # 连续段的状态来自数据库：第 5、6 件只延长已有的缺陷预警
        assert [w.streak_length for w in result.updated_warnings] == [6]
        assert service.queries.recent_warnings()["total"] == 1

    with QualityService(detector, db, ProductionLine(pieces), reset=True) as service:
        assert service.progress()["processed"] == 0 and service.line.position == 0
        assert service.queries.recent_warnings()["total"] == 0


def test_existing_records_from_another_schedule_are_rejected(tmp_path, truth_detector):
    db = tmp_path / "quality.db"
    line = synthetic_line(seed=1)
    with QualityService(truth_detector(by_truth(line)), db, line) as service:
        service.process_next_batch(6)

    other = synthetic_line(seed=2)
    with pytest.raises(ValueError, match="排产不一致.*reset"):
        QualityService(truth_detector(by_truth(other)), db, other)
