"""共用训练部分（CPU）：Focal Loss 的取值、每个 epoch 另记与损失函数无关的交叉熵（NLL）。"""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from idam.training import FocalLoss, fit, run_epoch

# 两个输入的 softmax 概率，logits 取其对数：真实类别的概率分别为 0.5 和 0.6
PROBS = torch.tensor([[0.5, 0.25, 0.25], [0.1, 0.6, 0.3]])
LOGITS = PROBS.log()
TARGETS = torch.tensor([0, 1])


def test_focal_loss_matches_hand_computed_value():
    # FL = −(1 − p)^γ log p，对每个输入取平均
    expected = (0.5**2 * math.log(1 / 0.5) + 0.4**2 * math.log(1 / 0.6)) / 2

    assert FocalLoss(gamma=2)(LOGITS, TARGETS).item() == pytest.approx(expected, rel=1e-6)


def test_focal_loss_default_gamma_is_2():
    assert FocalLoss().gamma == 2.0
    assert FocalLoss()(LOGITS, TARGETS).item() == pytest.approx(FocalLoss(gamma=2)(LOGITS, TARGETS).item())


def test_focal_loss_alpha_weights_each_input_by_its_true_class():
    alpha = [0.2, 0.5, 0.3]
    expected = (0.2 * 0.5**2 * math.log(1 / 0.5) + 0.5 * 0.4**2 * math.log(1 / 0.6)) / 2

    assert FocalLoss(gamma=2, alpha=alpha)(LOGITS, TARGETS).item() == pytest.approx(expected, rel=1e-6)


def test_focal_loss_with_gamma_0_equals_cross_entropy():
    logits = torch.randn(16, 6, generator=torch.Generator().manual_seed(0)) * 3
    targets = torch.arange(16) % 6

    assert FocalLoss(gamma=0)(logits, targets).item() == pytest.approx(F.cross_entropy(logits, targets).item(), rel=1e-6)


def test_focal_loss_is_smaller_than_cross_entropy_and_has_finite_gradients():
    logits = (torch.randn(16, 6, generator=torch.Generator().manual_seed(1)) * 10).requires_grad_()
    targets = torch.arange(16) % 6

    loss = FocalLoss(gamma=2)(logits, targets)
    loss.backward()

    assert loss.item() < F.cross_entropy(logits, targets).item()
    assert torch.isfinite(logits.grad).all()


def test_focal_loss_rejects_negative_gamma():
    with pytest.raises(ValueError, match="gamma"):
        FocalLoss(gamma=-1)


def _toy_loaders():
    gen = torch.Generator().manual_seed(0)
    x, y = torch.randn(10, 4, generator=gen), torch.arange(10) % 3
    loader = DataLoader(TensorDataset(x, y), batch_size=4)  # 最后一批只有 2 个输入
    return x, y, {"train": loader, "val": loader}


def test_run_epoch_reports_the_criterion_loss_and_a_criterion_independent_nll():
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    x, y, loaders = _toy_loaders()
    criterion = FocalLoss(gamma=2)

    result = run_epoch(model, loaders["val"], criterion, torch.device("cpu"))

    with torch.no_grad():
        logits = model(x)
    assert result.loss == pytest.approx(criterion(logits, y).item(), rel=1e-5)
    assert result.nll == pytest.approx(F.cross_entropy(logits, y).item(), rel=1e-5)
    assert result.labels == y.tolist() and result.preds == logits.argmax(1).tolist()
    assert result.accuracy == pytest.approx((logits.argmax(1) == y).float().mean().item())


def test_fit_history_records_validation_nll_next_to_the_criterion_loss():
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    x, y, loaders = _toy_loaders()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    result = fit("toy", model, loaders, criterion, optimizer, 3, torch.device("cpu"), lambda _: None, lambda *_: None)

    history = result.history
    assert list(history.columns) == ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_nll", "lr", "seconds"]
    with torch.no_grad():
        logits = model(x)  # 第 3 个 epoch 训练后的模型，即最后一行验证所用的模型
    assert history["val_nll"].iloc[-1] == pytest.approx(F.cross_entropy(logits, y).item(), rel=1e-5)
    assert history["val_loss"].iloc[-1] == pytest.approx(criterion(logits, y).item(), rel=1e-5)
