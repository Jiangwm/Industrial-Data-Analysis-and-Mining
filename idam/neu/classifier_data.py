"""NEU-CLS 分类模型的输入：灰度图复制为 3 通道，缩放到 224 × 224，按 ImageNet 统计量归一化。"""

import random

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from idam.neu.metadata import CLASS_NAMES

INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomRotate90:
    """以等概率旋转 0°、90°、180°、270°。图像为正方形，旋转后尺寸不变。"""

    _ops = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)

    def __call__(self, image: Image.Image) -> Image.Image:
        op = random.choice(self._ops)
        return image if op is None else image.transpose(op)


def build_transform(train: bool) -> transforms.Compose:
    """训练时增强：水平/竖直翻转、90° 旋转、轻微亮度/对比度扰动（模拟光照波动）。"""
    steps: list = [transforms.Resize((INPUT_SIZE, INPUT_SIZE))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            RandomRotate90(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class NeuClsDataset(Dataset):
    """划分表的若干行 → (3×224×224 张量, 类别 ID)。图片在构造时读入内存。"""

    def __init__(self, rows: pd.DataFrame, train: bool):
        self.image_ids = rows["image_id"].tolist()
        self.labels = [CLASS_NAMES.index(c) for c in rows["defect_class"]]
        # convert("RGB") 把单通道灰度复制到三个通道，适配 ImageNet 预训练权重
        self.images = [Image.open(p).convert("RGB") for p in rows["cls_path"]]
        self.transform = build_transform(train)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.transform(self.images[index]), self.labels[index]
