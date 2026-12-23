"""NEU-CLS 分类模型：torchvision 的 ImageNet 预训练网络，替换最后的全连接层。"""

from torch import nn
from torchvision import models

CLASSIFIERS = ("resnet18", "efficientnet_b0")


def build_classifier(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise KeyError(f"未知的分类模型 {name!r}，可选：{', '.join(CLASSIFIERS)}")
    return model
