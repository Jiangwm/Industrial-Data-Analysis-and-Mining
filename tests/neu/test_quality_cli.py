"""S3 质检服务命令行：在合成的 NEU 数据上用桩检测器跑 run / summary，检查数据库、续跑、汇总文件与项目配置。"""

import hashlib
import json

import pandas as pd
import pytest

from idam.config import load_config
from idam.neu.dataset import build_split_table
from idam.neu.export_split import write_split
from idam.neu.quality import QualityQueries, QualitySettings
from idam.neu.quality.cli import main

CONFIG = """
cls_dir = "{root}/NEU-CLS"
det_dir = "{root}/NEU-DET"
results_dir = "{results}"
split_seed = 42

[detector]
name = "yolo_x"
weights = "x.pt"
imgsz = 416
conf = 0.25
iou = 0.5

[quality]
db_path = "{results}/quality/quality.db"
n_machines = 2
seed = {seed}
start_time = 2026-12-28T08:00:00
interval_s = 60
warning_streak = 2
batch_size = 4

[quality.injection]
machine_id = 2
defect_class = "scratches"
start_fraction = 0.5
share = 0.5
"""
OUTPUTS = ("quality.db", "pieces.csv", "machine_counts.csv", "injection_share.csv", "warnings.csv", "summary.json",
           "quality_line_summary.png")


@pytest.fixture
def project(tmp_path, write_neu):
    """合成数据（每类 20 张 → 测试集 18 张）与共用划分表；返回 (写配置的函数, 划分表, 结果目录)。"""
    root = write_neu(n_per_class=20)
    results = tmp_path / "results"
    split = build_split_table(root / "NEU-CLS", root / "NEU-DET")
    write_split(split, results / "split.csv")

    def config(seed: int = 3):
        path = tmp_path / f"neu_{seed}.toml"
        path.write_text(CONFIG.format(root=root.as_posix(), results=results.as_posix(), seed=seed), encoding="utf-8")
        return str(path)

    return config, split, results


@pytest.fixture
def stub(truth_detector):
    """划分表 → 测试集图片的桩检测器：检出 = 图片所属的缺陷类别；龟裂图片未检出。"""
    def make(split: pd.DataFrame):
        test = split[split["subset"] == "test"]
        return truth_detector(zip(test["image_id"], test["defect_class"]))

    return make


def test_run_writes_the_database_and_the_summary(project, stub, capsys):
    make_config, split, results = project
    config = make_config()
    detector = stub(split)

    summary = main(["run", "--config", config, "--device", "cpu"], detector=detector)

    out_dir = results / "quality"
    assert all((out_dir / name).is_file() for name in OUTPUTS)
    assert len(detector.calls) == 18 and summary["n_processed"] == summary["n_scheduled"] == 18
    queries = QualityQueries.from_path(out_dir / "quality.db")
    try:
        assert queries.defect_counts()["n_pieces"] == 18
        assert queries.defect_counts()["n_pieces_without_defect"] == 3   # 3 张龟裂图片
        assert queries.recent_warnings(limit=100)["total"] == summary["n_warnings"]
    finally:
        queries.close()

    pieces = pd.read_csv(out_dir / "pieces.csv")
    assert len(pieces) == 18 and set(pieces["machine_id"]) == {1, 2}
    assert (pieces["main_matches_truth"] == (pieces["true_class"] != "crazing")).all()
    shares = pd.read_csv(out_dir / "injection_share.csv").set_index(["machine_id", "half"])
    # 9 轮，第 6 件起为后半段；2 号机台后半段 4 个时位中 2 个预先放入划痕
    assert shares.loc[(2, "second"), "n_pieces"] == 4 and shares.loc[(2, "second"), "n_true"] >= 2
    assert shares.loc[(2, "second"), "main_detected_share"] == shares.loc[(2, "second"), "true_share"]
    counts = pd.read_csv(out_dir / "machine_counts.csv")
    assert counts["n_main_pieces"].sum() == 18 and len(counts) == 2 * 7
    assert set(counts.loc[counts["defect_class_zh"] == "未检出", "defect_class"]) == {"none"}
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["agreement"]["n_without_detection"] == 3 and saved["settings"]["warning_streak"] == 2
    # 各机台的趋势：每桶 10 个生产间隔（10 分钟），9 件 → 08:00~08:08 落在以最新一件结尾的一桶中
    assert saved["settings"]["trend_bucket_minutes"] == 10.0
    trends = {t["machine_id"]: t for t in saved["machine_trends"]}
    assert set(trends) == {1, 2} and [b["n_pieces"] for b in trends[2]["buckets"]] == [9]
    assert trends[2]["buckets"][-1]["end_time"] == trends[2]["last_time"] == "2026-12-28 08:08:00"
    assert "缺陷预警" in capsys.readouterr().out


def test_run_resumes_and_reset_starts_over(project, stub, capsys):
    make_config, split, results = project
    config = make_config()
    db = results / "quality" / "quality.db"
    first = main(["run", "--config", config, "--device", "cpu"], detector=stub(split))

    again = stub(split)
    second = main(["run", "--config", config, "--device", "cpu"], detector=again)
    assert again.calls == [] and "从第 19 件续跑" in capsys.readouterr().out   # 已处理完，不再检测
    assert second == first

    reset = stub(split)
    third = main(["run", "--config", config, "--device", "cpu", "--reset", "--batch-size", "5"], detector=reset)
    assert len(reset.calls) == 18 and third == first
    assert db.is_file()

    capsys.readouterr()
    with pytest.raises(SystemExit):   # 参数不合法时在清空数据库之前退出
        main(["run", "--config", config, "--device", "cpu", "--reset", "--batch-size", "0"], detector=stub(split))
    assert "--batch-size" in capsys.readouterr().err
    assert main(["summary", "--config", config]) == first


def test_summary_is_read_only_and_checks_the_schedule(project, stub):
    make_config, split, results = project
    config = make_config()
    first = main(["run", "--config", config, "--device", "cpu"], detector=stub(split))
    db = results / "quality" / "quality.db"
    digest = hashlib.sha256(db.read_bytes()).hexdigest()

    assert main(["summary", "--config", config]) == first
    assert hashlib.sha256(db.read_bytes()).hexdigest() == digest

    with pytest.raises(SystemExit, match="排产不一致"):
        main(["summary", "--config", make_config(seed=4)])
    with pytest.raises(SystemExit, match="排产不一致.*--reset"):
        main(["run", "--config", make_config(seed=4), "--device", "cpu"], detector=stub(split))


def test_missing_split_and_database_are_reported(project, stub):
    make_config, split, results = project
    config = make_config()
    with pytest.raises(SystemExit, match="quality run"):
        main(["summary", "--config", config])
    (results / "split.csv").unlink()
    with pytest.raises(SystemExit, match="export_split"):
        main(["run", "--config", config, "--device", "cpu"], detector=stub(split))


def test_project_config_quality_section():
    settings = QualitySettings.from_config(load_config("configs/neu.toml")["quality"])

    assert (settings.line.n_machines, settings.warning_streak, settings.db_path) == (4, 3, "results/neu/quality/quality.db")
    assert settings.trend_bucket_minutes == 10.0
    injection = settings.line.injection
    assert (injection.machine_id, injection.defect_class, injection.start_fraction) == (3, "scratches", 0.5)
