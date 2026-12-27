"""PyTorch 训练的公共部分：训练设备检查、随机种子与确定性设置、训练日志、交叉熵的类别权重、Focal Loss、
AdamW 与余弦退火、一个 epoch 的训练 / 评估循环（支持混合精度）、按验证集选最优 epoch 的训练循环。

NEU 分类与对照实验（idam.neu.train_classifier、ablation）与轴承 1D-CNN、RNN / LSTM（idam.bearing.train_cnn、
train_rnn、train_rul_lstm）共用。
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

CLASS_WEIGHTS = ("balanced", "none")  # [cnn]、[rnn] class_weight 的可选值


def resolve_device(name: str) -> torch.device:
    """命令行 --device 的取值 → torch.device；要求 CUDA 但没有可用的 GPU 时以 SystemExit 报错。"""
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("错误：未检测到可用的 CUDA GPU。请检查 PyTorch 是否为 CUDA 构建，或用 --device cpu 在 CPU 上训练。")
    return torch.device(name)


def device_name(device: torch.device) -> str | None:
    """GPU 型号，写入 metrics.json；CPU 上为 None。"""
    return torch.cuda.get_device_name(device) if device.type == "cuda" else None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_deterministic() -> None:
    """让 CUDA 上的训练可复现：cuBLAS 使用固定大小的工作区（CUBLAS_WORKSPACE_CONFIG，已设置时不覆盖），
    cuDNN 不按速度自动选算法、只用确定性算法。须在第一次调用 cuBLAS 之前执行，即在网络第一次前向之前。"""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def check_class_weight(mode: str, section: str) -> str:
    """[section] class_weight 只能取 CLASS_WEIGHTS 中的值，拼错时报 ValueError，避免悄悄关掉类别加权。

    section 为配置节名（如 "cnn"、"rnn"），只用于报错信息。
    """
    if mode not in CLASS_WEIGHTS:
        raise ValueError(f"[{section}] class_weight 应为 {' 或 '.join(map(repr, CLASS_WEIGHTS))}，实际为 {mode!r}")
    return mode


def class_weights(mode: str, y: np.ndarray, n_classes: int, section: str) -> np.ndarray | None:
    """交叉熵的类别权重。y 为每个训练单元的类别下标（1D-CNN 为片段，RNN / LSTM 为序列）。

    "balanced" 与 scikit-learn 相同：第 c 类的权重为 len(y) / (n_classes × y 中第 c 类的个数)；
    "none" 不加权，返回 None。
    """
    if check_class_weight(mode, section) == "none":
        return None
    counts = np.bincount(y, minlength=n_classes)
    return len(y) / (n_classes * counts)


def cross_entropy(weights: np.ndarray | None, device: torch.device) -> nn.CrossEntropyLoss:
    """按 class_weights 的结果加权的交叉熵；weights 为 None 时不加权。"""
    return nn.CrossEntropyLoss(weight=None if weights is None else torch.tensor(weights, dtype=torch.float32, device=device))


class FocalLoss(nn.Module):
    """多分类 Focal Loss（Lin et al., 2017）：FL = −α_y · (1 − p_y)^γ · log p_y，对一个 batch 内的每个输入取平均。

    p_y 为真实类别的 softmax 概率。(1 − p_y)^γ 压低已分对、置信度高的输入的损失，γ 越大压得越多；
    γ = 0 且不给 alpha 时等于交叉熵。alpha 为各类别的权重（长度为类别数），不给时都为 1。
    给 alpha 时除以 batch 内的输入个数，而 nn.CrossEntropyLoss(weight=...) 除以权重之和，两者不同。
    在 float32 下计算，混合精度训练时不受 float16 精度影响。
    """

    def __init__(self, gamma: float = 2.0, alpha: Sequence[float] | None = None):
        super().__init__()
        if gamma < 0:
            raise ValueError(f"Focal Loss 的 gamma 应 ≥ 0，实际为 {gamma}")
        self.gamma = float(gamma)
        self.register_buffer("alpha", None if alpha is None else torch.as_tensor(alpha, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits.float(), dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)
        modulating = (1 - log_p.exp()).clamp(min=0) ** self.gamma
        loss = -modulating * log_p
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()


def adamw(network: nn.Module, cfg: dict) -> torch.optim.AdamW:
    """network 全部参数的 AdamW，学习率与 weight decay 取 cfg 的 lr、weight_decay。"""
    return torch.optim.AdamW(network.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def adamw_cosine(network: nn.Module, cfg: dict):
    """AdamW（cfg 的 lr、weight_decay）与在 cfg["epochs"] 个 epoch 内余弦退火到 0 的学习率，返回 (optimizer, scheduler)。"""
    optimizer = adamw(network, cfg)
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])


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


@dataclass
class EpochResult:
    loss: float  # criterion 在全部输入上的平均
    accuracy: float
    nll: float  # 交叉熵（负对数似然）在全部输入上的平均：不加类别权重、不做 label smoothing，可在不同损失函数之间比较
    labels: list[int]
    preds: list[int]


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=False) -> EpochResult:
    """训练（传入 optimizer）或评估一个 epoch。"""
    training = optimizer is not None
    model.train(training)
    total_loss, total_nll, labels, preds = 0.0, 0.0, [], []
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
            total_nll += F.cross_entropy(logits.detach().float(), targets, reduction="sum").item()
            labels += targets.tolist()
            preds += logits.argmax(1).tolist()
    accuracy = float(np.mean(np.asarray(labels) == np.asarray(preds)))
    return EpochResult(total_loss / len(labels), accuracy, total_nll / len(labels), labels, preds)


@dataclass
class FitResult:
    history: pd.DataFrame  # 每个 epoch 一行：epoch、train_loss、train_acc、val_loss、val_acc、val_nll、lr、seconds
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
    save_best(epoch, val_acc, val_loss) 保存当前权重。val_loss 为 criterion 的值，val_nll 为不随 criterion
    变化的交叉熵，用于比较不同的损失函数。scheduler 不为 None 时在每个 epoch 末 step 一次，
    history 的 lr 为该 epoch 训练时的学习率。每个 epoch 用 log 写一行，以 [name] 开头，更优的 epoch 末尾标 *。
    """
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    history, best_key, best_epoch = [], None, 0
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler, amp)
        val = run_epoch(model, loaders["val"], criterion, device, amp=amp)
        if scheduler is not None:
            scheduler.step()
        seconds = time.perf_counter() - start
        history.append({"epoch": epoch, "train_loss": train.loss, "train_acc": train.accuracy, "val_loss": val.loss,
                        "val_acc": val.accuracy, "val_nll": val.nll, "lr": lr, "seconds": seconds})
        key = (val.accuracy, -val.loss)
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_epoch = key, epoch
            save_best(epoch, val.accuracy, val.loss)
        log(f"[{name}] epoch {epoch:2d}  train loss {train.loss:.4f} acc {train.accuracy:.4f}  "
            f"val loss {val.loss:.4f} acc {val.accuracy:.4f}  {seconds:.1f}s{'  *' if improved else ''}")
    return FitResult(pd.DataFrame(history), best_epoch, best_key[0], -best_key[1])
