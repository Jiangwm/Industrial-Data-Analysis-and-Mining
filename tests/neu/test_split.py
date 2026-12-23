"""S1 NEU 部分：CLS 与 DET 共用的划分表。"""

import pytest

from idam.neu.dataset import build_split_table
from idam.neu.metadata import BY_CLS_PREFIX, CLASS_NAMES


def test_same_image_lands_in_same_subset_for_cls_and_det(neu_root, write_neu):
    write_neu(n_per_class=20)

    table = build_split_table(neu_root / "NEU-CLS", neu_root / "NEU-DET")

    assert len(table) == 120 and table["image_id"].is_unique
    for _, row in table.iterrows():
        cls_prefix, cls_number = row["cls_path"].stem.split("_")
        # Cr_7.bmp 与 crazing_7.jpg/.xml 在同一行，即同一子集
        assert f"{BY_CLS_PREFIX[cls_prefix].name}_{cls_number}" == row["image_id"]
        assert row["det_image"].stem == row["det_annotation"].stem == row["image_id"]


def test_each_class_is_split_7_to_1_5_to_1_5(neu_root, write_neu):
    write_neu(n_per_class=20)

    table = build_split_table(neu_root / "NEU-CLS", neu_root / "NEU-DET")

    counts = table.groupby(["defect_class", "subset"]).size().unstack()
    assert list(counts.index) == sorted(CLASS_NAMES)
    assert (counts["train"] == 14).all()
    assert (counts["val"] == 3).all()
    assert (counts["test"] == 3).all()


def test_split_is_reproducible_with_seed(neu_root, write_neu):
    write_neu(n_per_class=20)
    cls_dir, det_dir = neu_root / "NEU-CLS", neu_root / "NEU-DET"

    first = build_split_table(cls_dir, det_dir, seed=42)
    again = build_split_table(cls_dir, det_dir, seed=42)
    other = build_split_table(cls_dir, det_dir, seed=7)

    assert first["subset"].tolist() == again["subset"].tolist()
    assert first["subset"].tolist() != other["subset"].tolist()


def test_cls_and_det_mismatch_is_reported(neu_root, write_neu):
    write_neu(n_per_class=5)
    (neu_root / "NEU-CLS" / "Sc_5.bmp").unlink()

    with pytest.raises(ValueError, match="scratches_5"):
        build_split_table(neu_root / "NEU-CLS", neu_root / "NEU-DET")
