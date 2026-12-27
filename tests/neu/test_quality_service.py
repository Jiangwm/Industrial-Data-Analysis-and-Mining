"""S3 质检服务：检测记录的写入、缺陷预警规则与续跑。桩检测器 + 内存 SQLite（续跑用临时文件），不用 GPU 与数据集。"""

from datetime import datetime, timedelta
import json
from pathlib import Path

import pandas as pd
import pytest

from idam.neu.detector import DetectedBox, ScriptedDetector
from idam.neu.metadata import CLASS_NAMES
from idam.neu.quality import LineSettings, Piece, ProductionLine, QualityService

S, I, P = "scratches", "inclusion", "patches"


def box(defect_class, confidence=0.9, x1=10.0, y1=20.0, x2=60.0, y2=120.0):
    return DetectedBox(defect_class, confidence, x1, y1, x2, y2)


# ---------- 检测记录 ----------


def test_image_with_several_boxes_writes_one_record_per_box(plant):
    p = plant()

    result = p.produce((2, [box(S, 0.6, 1.5, 2.5, 30.0, 190.0), box(I, 0.8, 100.0, 50.0, 140.0, 80.0)]))

    listed = p.queries.list_records()
    assert listed["total"] == 2
    records = listed["records"]
    assert {r["piece_id"] for r in records} == {1} and {r["machine_id"] for r in records} == {2}
    assert [(r["defect_class"], r["confidence"], r["box"]) for r in records] == [
        (I, 0.8, [100.0, 50.0, 140.0, 80.0]), (S, 0.6, [1.5, 2.5, 30.0, 190.0])]
    assert {r["image_id"] for r in records} == {"img_1"} and {r["timestamp"] for r in records} == {p.time(1)}
    # 一件只算一件，主缺陷为置信度最高的框
    piece = result.pieces[0]
    assert (piece.n_boxes, piece.main_defect, piece.main_confidence, piece.defect_classes) == (2, I, 0.8, (I, S))
    assert p.queries.defect_counts()["n_pieces"] == 1


def test_image_without_defect_writes_one_record_with_empty_defect_class(plant):
    p = plant()

    result = p.produce((1, S), (1, None), (1, [box(P, 0.7)]))

    records = p.queries.list_records(defect_class="none")["records"]
    assert len(records) == 1
    assert records[0] | {"record_id": None} == {
        "record_id": None, "piece_id": 2, "machine_id": 1, "timestamp": p.time(2), "image_id": "img_2",
        "defect_class": None, "defect_class_zh": None, "confidence": None, "box": None,
    }
    assert result.pieces[1].to_dict()["main_defect"] is None and result.pieces[1].n_boxes == 0
    # 件数连续：3 件都在表中，件序号 1、2、3
    pieces = p.queries.pieces(machine_id=1)
    assert [(x["piece_id"], x["machine_seq"], x["main_defect"]) for x in pieces] == [(1, 1, S), (2, 2, None), (3, 3, P)]
    counts = p.queries.defect_counts()
    assert (counts["n_pieces"], counts["n_pieces_without_defect"], counts["n_boxes"]) == (3, 1, 2)


def test_batch_result_is_json_ready(plant):
    p = plant()

    result = p.produce((1, S), (1, S), (1, S)).to_dict()

    assert result["n_pieces"] == 3 and result["processed"] == 3 and result["total"] is None
    assert result["pieces"][0] == {
        "piece_id": 1, "machine_id": 1, "machine_seq": 1, "timestamp": p.time(1), "image_id": "img_1", "n_boxes": 1,
        "main_defect": S, "main_confidence": 0.9, "defect_classes": [S], "main_defect_zh": "划痕",
    }
    warning = result["new_warnings"][0]
    assert warning["defect_class_zh"] == "划痕" and warning["triggered_at"] == p.time(3)
    json.dumps(result, allow_nan=False)  # 只含 JSON 原生类型


def test_detector_failure_writes_nothing_and_does_not_advance_the_line(plant):
    class Failing(ScriptedDetector):
        def detect(self, image):
            if Path(image).stem == "img_2":
                raise RuntimeError("相机掉线")
            return super().detect(image)

    p = plant()
    p.service.detector = Failing()
    line = ProductionLine([p.piece(1, S), p.piece(1, S)])
    p.service.line = line

    with pytest.raises(RuntimeError, match="相机掉线"):
        p.service.process_next_batch(2)

    assert p.queries.defect_counts()["n_pieces"] == 0 and line.position == 0


def test_pieces_already_recorded_are_rejected(plant):
    p = plant()
    first = p.piece(1, S)
    p.service.process_pieces([first])

    with pytest.raises(ValueError, match="件号 1"):
        p.service.process_pieces([p.piece(1, I), first])

    assert p.queries.list_records()["total"] == 1


# ---------- 缺陷预警 ----------


def test_three_consecutive_pieces_with_the_same_main_defect_trigger_one_warning(plant):
    p = plant()

    first = p.produce((1, S), (1, S))
    third = p.produce((1, S))

    assert first.new_warnings == ()
    (warning,) = third.new_warnings
    assert (warning.machine_id, warning.defect_class, warning.streak_length) == (1, S, 3)
    assert (warning.first_piece_id, warning.last_piece_id, warning.triggered_at) == (1, 3, datetime(2026, 12, 28, 8, 3))
    assert warning.cause_summary is None
    assert p.queries.recent_warnings()["total"] == 1


def test_longer_streak_updates_the_open_warning_instead_of_triggering_again(plant):
    p = plant()
    p.produce((1, S), (1, S), (1, S))

    result = p.produce((1, S), (1, S))

    assert result.new_warnings == ()
    (updated,) = result.updated_warnings   # 一批中延长两次，只报告最终状态
    assert (updated.streak_length, updated.first_piece_id, updated.last_piece_id) == (5, 1, 5)
    warnings = p.queries.recent_warnings()
    assert warnings["total"] == 1
    assert warnings["warnings"][0] | {"warning_id": None} == {
        "warning_id": None, "machine_id": 1, "defect_class": S, "defect_class_zh": "划痕",
        "triggered_at": p.time(3), "streak_length": 5, "first_piece_id": 1, "last_piece_id": 5,
        "last_piece_time": p.time(5), "ongoing": True, "cause_summary": None,
    }


def test_warning_triggers_again_only_after_a_different_main_defect_breaks_the_streak(plant):
    p = plant()
    p.produce((1, S), (1, S), (1, S), (1, S))

    p.produce((1, I), (1, S), (1, S))
    assert p.queries.recent_warnings()["total"] == 1   # 中断后只有 2 件，不触发

    result = p.produce((1, S))
    (warning,) = result.new_warnings
    assert (warning.first_piece_id, warning.streak_length, warning.triggered_at) == (6, 3, datetime(2026, 12, 28, 8, 8))
    old = p.queries.recent_warnings()["warnings"][1]
    assert (old["streak_length"], old["last_piece_id"], old["ongoing"]) == (4, 4, False)


def test_piece_without_defect_breaks_the_streak(plant):
    p = plant()

    p.produce((1, S), (1, S), (1, None), (1, S), (1, S))
    assert p.queries.recent_warnings()["total"] == 0

    (warning,) = p.produce((1, S)).new_warnings
    assert warning.first_piece_id == 4 and warning.streak_length == 3


def test_pieces_of_other_machines_do_not_break_the_streak(plant):
    p = plant()

    result = p.produce((1, S), (2, I), (1, S), (2, None), (3, S), (1, S))

    (warning,) = result.new_warnings
    assert (warning.machine_id, warning.first_piece_id, warning.last_piece_id) == (1, 1, 6)
    assert p.queries.recent_warnings(machine_id=2)["total"] == 0


def test_each_machine_has_its_own_streak(plant):
    p = plant()

    result = p.produce((1, S), (2, S), (1, S), (2, S), (2, S), (1, S))

    assert [(w.machine_id, w.last_piece_id) for w in result.new_warnings] == [(2, 5), (1, 6)]


def test_main_defect_is_the_most_confident_box(plant):
    p = plant()

    # 第 2 件的主缺陷是夹杂（0.9），划痕框（0.5）不延续划痕的连续段
    p.produce((1, S), (1, [box(S, 0.5), box(I, 0.9)]), (1, S))
    assert p.queries.recent_warnings()["total"] == 0

    result = p.produce((1, [box(S, 0.3), box(I, 0.8)]), (1, [box(I, 0.7), box(S, 0.6)]), (1, I))
    assert [(w.defect_class, w.first_piece_id) for w in result.new_warnings] == [(I, 4)]


def test_cause_lookup_fills_the_cause_summary_once_per_warning(plant):
    calls = []

    def lookup(defect_class):
        calls.append(defect_class)
        return {S: "轧辊表面有硬质异物，检查导卫与辊面"}.get(defect_class)

    p = plant(cause_lookup=lookup)
    p.produce((1, S), (1, S), (1, S), (1, S), (2, P), (2, P), (2, P))

    assert calls == [S, P]
    warnings = {w["defect_class"]: w for w in p.queries.recent_warnings()["warnings"]}
    assert warnings[S]["cause_summary"] == "轧辊表面有硬质异物，检查导卫与辊面"
    assert warnings[P]["cause_summary"] is None


def test_warning_streak_is_configurable(plant):
    p = plant(warning_streak=2)

    result = p.produce((1, S), (1, S))

    assert [w.streak_length for w in result.new_warnings] == [2]
    assert "连续 2 件" in p.queries.recent_warnings()["rule"]
    with pytest.raises(ValueError, match="warning_streak"):
        QualityService(ScriptedDetector(), warning_streak=0)


# ---------- 产线与续跑 ----------


def synthetic_line(n_per_class=4, seed=1, injection=None) -> ProductionLine:
    images = pd.DataFrame([
        {"image_id": f"{name}_{i}", "defect_class": name, "det_image": f"IMAGES/{name}_{i}.jpg"}
        for name in CLASS_NAMES for i in range(1, n_per_class + 1)
    ])
    return ProductionLine.from_images(images, LineSettings(n_machines=3, seed=seed, injection=injection,
                                                           start_time=datetime(2026, 12, 28, 8), interval_s=30))


def truth_detector(line: ProductionLine) -> ScriptedDetector:
    """检出 = 图片所属的缺陷类别；龟裂图片未检出。"""
    return ScriptedDetector({p.image_id: [] if p.true_class == "crazing" else [box(p.true_class, 0.8)] for p in line.pieces})


def test_next_batch_processes_the_line_in_order_until_done():
    line = synthetic_line()
    with QualityService(truth_detector(line), ":memory:", line, batch_size=5) as service:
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


def test_service_resumes_from_an_existing_database_with_the_streak_state(tmp_path):
    db = tmp_path / "quality.db"
    pieces = [Piece(n, 1, n, datetime(2026, 12, 28, 8) + timedelta(minutes=n), f"img_{n}", Path(f"img_{n}.jpg"), S)
              for n in range(1, 7)]
    detector = ScriptedDetector(default=[box(S)])

    with QualityService(detector, db, ProductionLine(pieces), batch_size=2) as service:
        service.process_next_batch()
        service.process_next_batch()   # 第 3 件触发

    line = ProductionLine(pieces)
    with QualityService(detector, db, line, batch_size=2) as service:
        assert line.position == 4   # 从第 5 件续跑
        result = service.process_next_batch()
        assert result.new_warnings == ()   # 连续段的状态来自数据库：第 5、6 件只延长已有的缺陷预警
        assert [w.streak_length for w in result.updated_warnings] == [6]
        assert service.queries.recent_warnings()["total"] == 1

    with QualityService(detector, db, ProductionLine(pieces), reset=True) as service:
        assert service.progress()["processed"] == 0 and service.line.position == 0
        assert service.queries.recent_warnings()["total"] == 0


def test_existing_records_from_another_schedule_are_rejected(tmp_path):
    db = tmp_path / "quality.db"
    line = synthetic_line(seed=1)
    with QualityService(truth_detector(line), db, line) as service:
        service.process_next_batch(6)

    other = synthetic_line(seed=2)
    with pytest.raises(ValueError, match="排产不一致.*reset"):
        QualityService(truth_detector(other), db, other)
