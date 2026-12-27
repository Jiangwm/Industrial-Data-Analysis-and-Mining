"""PyTorch 训练的公共部分：随机种子、训练日志、一个 epoch 的训练 / 评估循环（支持混合精度）。

NEU 分类（idam.neu.train_classifier）与轴承 1D-CNN（idam.bearing.train_cnn）共用。
"""

from pathlib import Path
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Logger:
    """同时打印到控制台并写入 train.log。"""

    def __init__(self, path: Path):
        self.file = open(path, "w", encoding="utf-8")

    def __call__(self, message: str) -> None:
        print(message, flush=True)
        self.file.write(message + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=False):
    """训练（传入 optimizer）或评估一个 epoch，返回 (平均损失, 准确率, 真实标签, 预测标签)。"""
    training = optimizer is not None
    model.train(training)
    total_loss, labels, preds = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
                loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(targets)
            labels += targets.tolist()
            preds += logits.argmax(1).tolist()
    accuracy = float(np.mean(np.asarray(labels) == np.asarray(preds)))
    return total_loss / len(labels), accuracy, labels, preds
