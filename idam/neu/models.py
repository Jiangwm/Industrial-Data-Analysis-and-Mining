"""NEU-CLS 分类模型：torchvision 的 ImageNet 预训练网络，替换最后的全连接层。"""

from collections.abc import Callable

from torch import nn
from torchvision import models


def _resnet18(num_classes: int) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _efficientnet_b0(num_classes: int) -> nn.Module:
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


_BUILDERS: dict[str, Callable[[int], nn.Module]] = {"resnet18": _resnet18, "efficientnet_b0": _efficientnet_b0}
CLASSIFIERS = tuple(_BUILDERS)


def build_classifier(name: str, num_classes: int) -> nn.Module:
    try:
        return _BUILDERS[name](num_classes)
    except KeyError:
        raise KeyError(f"未知的分类模型 {name!r}，可选：{', '.join(CLASSIFIERS)}") from None
