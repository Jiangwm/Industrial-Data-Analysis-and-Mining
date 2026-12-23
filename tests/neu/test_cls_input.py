"""S1 NEU 部分：单通道灰度图转为 3 通道预训练模型的输入。"""

import torch

from idam.neu.classifier_data import NeuClsDataset
from idam.neu.dataset import build_split_table
from idam.neu.metadata import CLASS_NAMES


def test_grayscale_bmp_becomes_3x224x224_with_class_label(neu_root, write_neu):
    write_neu(n_per_class=20)
    table = build_split_table(neu_root / "NEU-CLS", neu_root / "NEU-DET")
    test_rows = table[table["subset"] == "test"]

    for train in (False, True):
        dataset = NeuClsDataset(test_rows, train=train)
        image, label = dataset[0]

        assert len(dataset) == 18
        assert image.shape == (3, 224, 224) and image.dtype == torch.float32
        assert label == CLASS_NAMES.index(test_rows.iloc[0]["defect_class"])


def test_eval_input_repeats_gray_level_on_all_channels(neu_root, write_neu):
    write_neu(n_per_class=20)
    table = build_split_table(neu_root / "NEU-CLS", neu_root / "NEU-DET")

    image, _ = NeuClsDataset(table, train=False)[0]

    # 去掉 ImageNet 归一化后，三个通道应是同一张灰度图
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    raw = image * std + mean
    assert torch.allclose(raw[0], raw[1], atol=1e-5) and torch.allclose(raw[1], raw[2], atol=1e-5)
