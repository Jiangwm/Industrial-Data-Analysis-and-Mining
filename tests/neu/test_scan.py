"""S1 NEU 部分：扫描 NEU-CLS 与 NEU-DET。"""

import pytest

from idam.neu.dataset import read_voc_boxes, scan_cls, scan_det


def test_cls_scan_ignores_non_image_files(neu_root, write_neu):
    write_neu(n_per_class=3)
    (neu_root / "NEU-CLS" / "Thumbs.db").write_bytes(b"\x00" * 64)
    (neu_root / "NEU-CLS" / "desktop.ini").write_text("[.ShellClassInfo]")

    table = scan_cls(neu_root / "NEU-CLS")

    assert len(table) == 18
    assert table["cls_path"].map(lambda p: p.suffix).eq(".bmp").all()
    assert sorted(table["defect_class"].unique()) == [
        "crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches",
    ]
    row = table.set_index("image_id").loc["rolled-in_scale_2"]
    assert row["cls_path"].name == "RS_2.bmp"
    assert row["number"] == 2


def test_cls_scan_reports_unknown_prefix(neu_root, write_neu):
    write_neu(n_per_class=1)
    (neu_root / "NEU-CLS" / "Xx_1.bmp").write_bytes((neu_root / "NEU-CLS" / "Cr_1.bmp").read_bytes())

    with pytest.raises(ValueError, match="Xx_1.bmp"):
        scan_cls(neu_root / "NEU-CLS")


def test_det_scan_pairs_images_with_annotations(neu_root, write_neu):
    write_neu(n_per_class=2)
    (neu_root / "NEU-DET" / "IMAGES" / "Thumbs.db").write_bytes(b"\x00")

    table = scan_det(neu_root / "NEU-DET")

    assert len(table) == 12
    row = table.set_index("image_id").loc["pitted_surface_2"]
    assert row["det_image"].name == "pitted_surface_2.jpg"
    assert row["det_annotation"].name == "pitted_surface_2.xml"


def test_det_scan_reports_missing_annotation(neu_root, write_neu):
    write_neu(n_per_class=2)
    (neu_root / "NEU-DET" / "ANNOTATIONS" / "scratches_1.xml").unlink()

    with pytest.raises(ValueError, match="scratches_1"):
        scan_det(neu_root / "NEU-DET")


def test_voc_boxes_use_each_object_name(neu_root, write_neu):
    write_neu(n_per_class=1)
    xml = neu_root / "NEU-DET" / "ANNOTATIONS" / "crazing_1.xml"
    xml.write_text(
        "<annotation><filename>crazing_1</filename>"
        "<size><width>200</width><height>200</height><depth>1</depth></size>"
        "<object><name>crazing</name><bndbox><xmin>1</xmin><ymin>10</ymin><xmax>108</xmax><ymax>121</ymax></bndbox></object>"
        "<object><name> inclusion </name><bndbox><xmin>150</xmin><ymin>5</ymin><xmax>200</xmax><ymax>200</ymax></bndbox></object>"
        "</annotation>",
        encoding="utf-8",
    )

    boxes = read_voc_boxes(xml)

    assert [b.defect_class for b in boxes] == ["crazing", "inclusion"]
    assert (boxes[0].xmin, boxes[0].ymin, boxes[0].xmax, boxes[0].ymax) == (1, 10, 108, 121)
    assert boxes[1].width == 50 and boxes[1].height == 195
