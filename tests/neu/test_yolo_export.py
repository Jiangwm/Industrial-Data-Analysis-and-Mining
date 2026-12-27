"""S1 NEU 部分：NEU-DET 的 VOC 标注转换为 YOLO 格式，按共用划分表生成数据集目录与 data.yaml。"""

from PIL import Image
import pytest
import yaml

from idam.config import load_config
from idam.neu.dataset import SUBSETS, Box, build_split_table
from idam.neu.export_yolo import main, read_exported
from idam.neu.metadata import CLASS_NAMES
from idam.neu.yolo_dataset import export_yolo, voc_box_to_yolo, yolo_counts, yolo_labels


def write_xml(path, objects, size=(200, 200), filename=None, folder="cr"):
    """写一个 VOC 标注；objects 为 [(name, xmin, ymin, xmax, ymax)]，size 为 None 时不写 <size>。"""
    size_xml = "" if size is None else f"<size><width>{size[0]}</width><height>{size[1]}</height><depth>1</depth></size>"
    objs = "".join(
        f"<object><name>{n}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax>"
        f"</bndbox></object>"
        for n, x1, y1, x2, y2 in objects
    )
    name = path.stem + ".jpg" if filename is None else filename
    path.write_text(
        f"<annotation><folder>{folder}</folder><filename>{name}</filename>{size_xml}{objs}</annotation>",
        encoding="utf-8",
    )


def parse(lines):
    return [(int(cls), *map(float, rest)) for cls, *rest in (line.split() for line in lines)]


# ---------- 坐标换算 ----------

def test_voc_pixel_indices_become_normalized_center_and_size():
    # 1 起始、含两端的像素序号：第 1~100 列即连续坐标 [0, 100]，第 51~100 行即 [50, 100]
    cx, cy, w, h = voc_box_to_yolo(Box("crazing", 1, 51, 100, 100), 200, 200)

    assert (cx, cy, w, h) == pytest.approx((0.25, 0.375, 0.5, 0.25))


def test_full_image_box_covers_exactly_zero_to_one():
    assert voc_box_to_yolo(Box("patches", 1, 1, 200, 200), 200, 200) == pytest.approx((0.5, 0.5, 1.0, 1.0))


def test_non_square_image_normalizes_x_by_width_and_y_by_height():
    assert voc_box_to_yolo(Box("scratches", 11, 1, 30, 20), 40, 20) == pytest.approx((0.5, 0.5, 0.5, 1.0))


def test_box_outside_the_image_is_clipped_to_zero_one():
    # 连续坐标 [-6, 250] × [-1, 150] 裁剪到 [0, 200] × [0, 150]
    cx, cy, w, h = voc_box_to_yolo(Box("inclusion", -5, 0, 250, 150), 200, 200)

    assert (cx, cy, w, h) == pytest.approx((0.5, 0.375, 1.0, 0.75))
    assert all(0.0 <= v <= 1.0 for v in (cx, cy, w, h))


def test_box_with_no_area_inside_the_image_is_rejected():
    with pytest.raises(ValueError, match="宽或高"):
        voc_box_to_yolo(Box("inclusion", 210, 1, 250, 50), 200, 200)


def test_labels_use_xml_size_and_one_line_per_object_with_each_object_name(tmp_path):
    image = tmp_path / "crazing_1.jpg"
    Image.new("RGB", (16, 16)).save(image)  # 实际尺寸与 <size> 不同时以 <size> 为准
    xml = tmp_path / "crazing_1.xml"
    write_xml(xml, [("crazing", 1, 1, 100, 50), ("inclusion", 151, 101, 200, 200), ("crazing", 21, 41, 60, 160)])

    labels = parse(yolo_labels(xml, image))

    assert [cls for cls, *_ in labels] == [0, 1, 0]  # 第二个框是夹杂，不跟随文件名
    assert labels[0][1:] == pytest.approx((0.25, 0.125, 0.5, 0.25))
    assert labels[1][1:] == pytest.approx((0.875, 0.75, 0.25, 0.5))
    assert labels[2][1:] == pytest.approx((0.2, 0.5, 0.2, 0.6))


def test_labels_fall_back_to_actual_image_size_without_size_element(tmp_path):
    image = tmp_path / "scratches_3.jpg"
    Image.new("RGB", (40, 20)).save(image)
    xml = tmp_path / "scratches_3.xml"
    write_xml(xml, [("scratches", 11, 1, 30, 20), ("scratches", 1, 1, 100, 10)], size=None)

    labels = parse(yolo_labels(xml, image))

    assert labels[0][1:] == pytest.approx((0.5, 0.5, 0.5, 1.0))
    assert labels[1][1:] == pytest.approx((0.5, 0.25, 1.0, 0.5))  # xmax = 100 超出 40 像素宽，裁剪到 1.0


def test_identical_duplicate_boxes_are_written_once(tmp_path):
    image = tmp_path / "crazing_120.jpg"
    Image.new("RGB", (200, 200)).save(image)
    xml = tmp_path / "crazing_120.xml"
    write_xml(xml, [("crazing", 1, 81, 117, 146), ("crazing", 1, 81, 117, 146), ("inclusion", 1, 81, 117, 146)])

    labels = parse(yolo_labels(xml, image))

    assert [cls for cls, *_ in labels] == [0, 1]  # 同一位置不同类别的框不算重复


def test_unknown_object_name_is_reported_with_the_file(tmp_path):
    image = tmp_path / "crazing_2.jpg"
    Image.new("RGB", (200, 200)).save(image)
    xml = tmp_path / "crazing_2.xml"
    write_xml(xml, [("crack", 1, 1, 10, 10)])

    with pytest.raises(ValueError, match="crazing_2.xml.*crack"):
        yolo_labels(xml, image)


# ---------- 数据集目录 ----------

@pytest.fixture
def split(neu_root, write_neu):
    write_neu(n_per_class=10)
    return build_split_table(neu_root / "NEU-CLS", neu_root / "NEU-DET")


def test_each_image_and_label_lands_in_its_shared_split_subset(split, tmp_path):
    out = tmp_path / "yolo"

    export_yolo(split, out)

    for _, row in split.iterrows():
        for subset in SUBSETS:
            image = out / "images" / subset / f"{row['image_id']}.jpg"
            label = out / "labels" / subset / f"{row['image_id']}.txt"
            assert image.exists() == label.exists() == (subset == row["subset"])
        copied = out / "images" / row["subset"] / f"{row['image_id']}.jpg"
        assert copied.read_bytes() == row["det_image"].read_bytes()
    for subset in SUBSETS:
        assert len(list((out / "images" / subset).iterdir())) == (split["subset"] == subset).sum()


def test_label_files_hold_the_converted_boxes(split, tmp_path):
    out = tmp_path / "yolo"

    export_yolo(split, out)

    row = split[split["image_id"] == "rolled-in_scale_4"].iloc[0]
    lines = (out / "labels" / row["subset"] / "rolled-in_scale_4.txt").read_text(encoding="utf-8").splitlines()
    # 合成标注为 1 个框 (1, 1, 100, 50)，<size> 200 × 200
    assert parse(lines) == [pytest.approx((4, 0.25, 0.125, 0.5, 0.25))]


def test_image_is_found_by_annotation_file_name_not_by_filename_or_folder(neu_root, write_neu, tmp_path):
    write_neu(n_per_class=10)
    xml = neu_root / "NEU-DET" / "ANNOTATIONS" / "patches_7.xml"
    # <filename> 与 <folder> 都指向别处，框里还有一个其他类别的框
    write_xml(xml, [("patches", 1, 1, 100, 100), ("scratches", 101, 1, 120, 200)],
              filename="scratches_9.jpg", folder="sc")
    split = build_split_table(neu_root / "NEU-CLS", neu_root / "NEU-DET")
    out = tmp_path / "yolo"

    export_yolo(split, out)

    subset = split.set_index("image_id").loc["patches_7", "subset"]
    image = out / "images" / subset / "patches_7.jpg"
    assert image.read_bytes() == (neu_root / "NEU-DET" / "IMAGES" / "patches_7.jpg").read_bytes()
    lines = (out / "labels" / subset / "patches_7.txt").read_text(encoding="utf-8").splitlines()
    assert [cls for cls, *_ in parse(lines)] == [2, 5]


def test_data_yaml_lists_the_six_defect_classes_in_order(split, tmp_path):
    out = tmp_path / "yolo"

    data_yaml = export_yolo(split, out)

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert data_yaml == out / "data.yaml"
    assert data["nc"] == 6
    assert data["names"] == dict(enumerate(CLASS_NAMES))
    assert data["names"][4] == "rolled-in_scale"
    assert data["path"] == out.resolve().as_posix()
    for subset in SUBSETS:
        assert (out / data[subset]).is_dir()
        assert data[subset] == f"images/{subset}"


def test_regeneration_removes_stale_files_and_follows_the_new_split(split, tmp_path):
    out = tmp_path / "yolo"
    export_yolo(split, out)
    (out / "images" / "train" / "old_1.jpg").write_bytes(b"stale")
    (out / "labels" / "train" / "old_1.txt").write_text("0 0.5 0.5 1 1")
    (out / "labels" / "train.cache").write_bytes(b"ultralytics cache")
    old_subset = split.set_index("image_id").loc["crazing_1", "subset"]
    new_subset = next(s for s in SUBSETS if s != old_subset)
    moved = split.copy()
    moved.loc[moved["image_id"] == "crazing_1", "subset"] = new_subset

    export_yolo(moved, out)

    assert not (out / "images" / "train" / "old_1.jpg").exists()
    assert not (out / "labels" / "train" / "old_1.txt").exists()
    assert not (out / "labels" / "train.cache").exists()
    for subset in SUBSETS:
        assert (out / "images" / subset / "crazing_1.jpg").exists() == (subset == new_subset)
        assert (out / "labels" / subset / "crazing_1.txt").exists() == (subset == new_subset)
    assert sum(len(list((out / "labels" / s).iterdir())) for s in SUBSETS) == len(split)


def test_regenerating_with_the_same_split_gives_identical_files(split, tmp_path):
    out = tmp_path / "yolo"
    export_yolo(split, out)
    first = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    export_yolo(split, out)

    assert {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()} == first


def test_counts_per_subset_come_from_the_generated_files(neu_root, write_neu, tmp_path):
    write_neu(n_per_class=10)
    write_xml(neu_root / "NEU-DET" / "ANNOTATIONS" / "inclusion_3.xml",
              [("inclusion", 1, 1, 10, 10), ("inclusion", 20, 20, 40, 40), ("scratches", 50, 1, 60, 200)])
    split = build_split_table(neu_root / "NEU-CLS", neu_root / "NEU-DET")
    out = tmp_path / "yolo"
    export_yolo(split, out)

    counts = yolo_counts(out)

    subset = split.set_index("image_id").loc["inclusion_3", "subset"]
    images = split.groupby(["defect_class", "subset"]).size().unstack()
    for name in CLASS_NAMES:
        for s in SUBSETS:
            assert counts.loc[name, f"images_{s}"] == images.loc[name, s]
    # 合成数据每张图 1 个同类框；inclusion_3 改为 2 个夹杂框 + 1 个划痕框
    for name in CLASS_NAMES:
        for s in SUBSETS:
            extra = int(s == subset) if name in ("inclusion", "scratches") else 0
            assert counts.loc[name, f"boxes_{s}"] == images.loc[name, s] + extra


# ---------- 命令行 ----------

CONFIG = """
cls_dir = "{root}/NEU-CLS"
det_dir = "{root}/NEU-DET"
results_dir = "{results}"
split_seed = 42
"""


def test_command_line_writes_the_shared_split_and_the_yolo_dataset(neu_root, write_neu, tmp_path):
    write_neu(n_per_class=10)
    config = tmp_path / "neu.toml"
    results = tmp_path / "results"
    config.write_text(CONFIG.format(root=neu_root.as_posix(), results=results.as_posix()), encoding="utf-8")

    data_yaml = main(["--config", str(config)])

    assert data_yaml == results / "yolo" / "data.yaml"
    split = build_split_table(neu_root / "NEU-CLS", neu_root / "NEU-DET")
    exported = {p.stem: p.parent.name for s in SUBSETS for p in (results / "yolo" / "labels" / s).glob("*.txt")}
    assert exported == dict(zip(split["image_id"], split["subset"]))
    assert (results / "split.csv").exists()
    assert (results / "yolo" / "counts.csv").exists()


def test_reading_the_exported_dataset_checks_it_against_the_split_without_rewriting(neu_root, write_neu, tmp_path):
    write_neu(n_per_class=10)
    config_path = tmp_path / "neu.toml"
    results = tmp_path / "results"
    config_path.write_text(CONFIG.format(root=neu_root.as_posix(), results=results.as_posix()), encoding="utf-8")
    data_yaml = main(["--config", str(config_path)])
    config = load_config(config_path)
    before = {p: p.stat().st_mtime_ns for p in results.rglob("*") if p.is_file()}

    split, found = read_exported(config)

    assert found == data_yaml
    expected = build_split_table(neu_root / "NEU-CLS", neu_root / "NEU-DET")
    for col in ("image_id", "subset", "det_image", "det_annotation"):
        assert split[col].tolist() == expected[col].tolist()
    assert {p: p.stat().st_mtime_ns for p in results.rglob("*") if p.is_file()} == before

    next((results / "yolo" / "images" / "test").iterdir()).unlink()
    with pytest.raises(SystemExit, match="test 子集.*export_yolo"):
        read_exported(config)

    data_yaml.write_text(data_yaml.read_text(encoding="utf-8").replace("path: ", "path: /moved"), encoding="utf-8")
    with pytest.raises(SystemExit, match="path.*export_yolo"):
        read_exported(config)
