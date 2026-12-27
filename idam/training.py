"""PyTorch 训练的公共部分：训练设备检查、随机种子、训练日志、一个 epoch 的训练 / 评估循环（支持混合精度）、
按验证集选最优 epoch 的训练循环。

NEU 分类（idam.neu.train_classifier）与轴承 1D-CNN（idam.bearing.train_cnn）共用。
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch


def resolve_device(name: str) -> torch.device:
    """命令行 --device 的取值 → torch.device；要求 CUDA 但没有可用的 GPU 时以 SystemExit 报错。"""
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("错误：未检测到可用的 CUDA GPU。请检查 PyTorch 是否为 CUDA 构建，或用 --device cpu 在 CPU 上训练。")
    return torch.device(name)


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
        for inputs, targets in loader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(inputs)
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


@dataclass
class FitResult:
    history: pd.DataFrame  # 每个 epoch 一行：epoch、train_loss、train_acc、val_loss、val_acc、lr、seconds
    best_epoch: int
    best_val_acc: float
    best_val_loss: float


def fit(
    name: str,
    model,
    loaders: dict,
    criterion,
    optimizer,
    epochs: int,
    device: torch.device,
    log: Callable[[str], None],
    save_best: Callable[[int, float, float], None],
    scheduler=None,
    amp: bool = False,
) -> FitResult:
    """在 loaders["train"] 上训练 epochs 个 epoch，每个 epoch 后在 loaders["val"] 上评估。

    最优 epoch 取验证准确率最高者，同分时取验证损失更低者；每当出现更优的 epoch，调用
    save_best(epoch, val_acc, val_loss) 保存当前权重。scheduler 不为 None 时在每个 epoch 末 step 一次，
    history 的 lr 为该 epoch 训练时的学习率。每个 epoch 用 log 写一行，以 [name] 开头，更优的 epoch 末尾标 *。
    """
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    history, best_key, best_epoch = [], None, 0
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc, _, _ = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler, amp)
        val_loss, val_acc, _, _ = run_epoch(model, loaders["val"], criterion, device, amp=amp)
        if scheduler is not None:
            scheduler.step()
        seconds = time.perf_counter() - start
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "lr": lr, "seconds": seconds})
        key = (val_acc, -val_loss)
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_epoch = key, epoch
            save_best(epoch, val_acc, val_loss)
        log(f"[{name}] epoch {epoch:2d}  train loss {train_loss:.4f} acc {train_acc:.4f}  "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}  {seconds:.1f}s{'  *' if improved else ''}")
    return FitResult(pd.DataFrame(history), best_epoch, best_key[0], -best_key[1])
