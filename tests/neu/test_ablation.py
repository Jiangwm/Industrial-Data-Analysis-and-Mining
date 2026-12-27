"""ResNet-18 对照实验（CPU、合成数据）：方案配置 → 损失函数与学习率调度、收敛指标、命令行运行与各组汇总。"""

import json
import math

import pandas as pd
import pytest
import torch
from torch import nn

from idam.config import load_config
from idam.neu import ablation
from idam.neu.ablation import build_loss, build_scheduler, convergence_stats, load_ablation, main
from idam.training import FocalLoss

LR = 1e-4
LOGITS = torch.tensor([[0.5, 0.25, 0.25], [0.1, 0.6, 0.3]]).log()
TARGETS = torch.tensor([0, 1])


def lr_sequence(schedule: dict, epochs: int, lr: float = LR) -> list[float]:
    """与 fit 相同的用法：每个 epoch 训练时的学习率，epoch 末 step 一次。"""
    optimizer = torch.optim.AdamW([torch.zeros(1, requires_grad=True)], lr=lr)
    scheduler = build_scheduler(schedule, optimizer, epochs)
    lrs = []
    for _ in range(epochs):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
    return lrs


# ---- 学习率调度 ----

def test_fixed_schedule_keeps_the_initial_learning_rate():
    assert build_scheduler({"name": "fixed"}, torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=LR), 5) is None
    assert lr_sequence({"name": "fixed"}, 5) == [LR] * 5


def test_step_schedule_multiplies_by_gamma_every_step_size_epochs():
    assert lr_sequence({"name": "step", "step_size": 2, "gamma": 0.5}, 6) == pytest.approx(
        [LR, LR, LR / 2, LR / 2, LR / 4, LR / 4], rel=1e-9)


def test_warmup_cosine_rises_linearly_then_anneals_by_cosine():
    lrs = lr_sequence({"name": "warmup_cosine", "warmup_epochs": 2, "start_factor": 0.25, "eta_min": 0.0}, 6)

    # warmup：0.25 → 0.625 → 1（× lr）；之后 4 个 epoch 从 lr 按 (1 + cos(πk/4)) / 2 退火
    cosine = [(1 + math.cos(math.pi * k / 4)) / 2 for k in range(4)]
    assert lrs == pytest.approx([LR * f for f in [0.25, 0.625] + cosine], rel=1e-9)


def test_warmup_cosine_respects_eta_min():
    lrs = lr_sequence({"name": "warmup_cosine", "warmup_epochs": 1, "start_factor": 0.5, "eta_min": 1e-6}, 5)

    assert lrs == pytest.approx([LR / 2] + [1e-6 + (LR - 1e-6) * (1 + math.cos(math.pi * k / 4)) / 2 for k in range(4)])


def test_warmup_must_be_shorter_than_training():
    with pytest.raises(ValueError, match="warmup_epochs"):
        lr_sequence({"name": "warmup_cosine", "warmup_epochs": 3}, 3)


@pytest.mark.parametrize("spec, message", [
    ({"name": "cosine"}, "schedule.name"),
    ({"name": "step", "step": 10}, "不支持参数"),
    ({"name": "step"}, "缺少参数"),
])
def test_invalid_schedule_configuration_is_rejected(spec, message):
    with pytest.raises(ValueError, match=message):
        build_scheduler(spec, torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=LR), 10)


# ---- 损失函数 ----

def test_cross_entropy_defaults_to_no_label_smoothing():
    loss = build_loss({"name": "cross_entropy"})

    assert type(loss) is nn.CrossEntropyLoss and loss.label_smoothing == 0.0


def test_label_smoothing_mixes_the_true_class_with_a_uniform_target():
    loss = build_loss({"name": "cross_entropy", "label_smoothing": 0.1})

    # (1 − ε) · (−log p_y) + ε · 各类 −log p_k 的平均
    nll = [math.log(2), math.log(1 / 0.6)]
    uniform = [(math.log(2) + 2 * math.log(4)) / 3, (math.log(10) + math.log(1 / 0.6) + math.log(1 / 0.3)) / 3]
    expected = sum(0.9 * a + 0.1 * b for a, b in zip(nll, uniform)) / 2
    assert type(loss) is nn.CrossEntropyLoss and loss.label_smoothing == 0.1
    assert loss(LOGITS, TARGETS).item() == pytest.approx(expected, rel=1e-6)


def test_focal_configuration_builds_focal_loss_with_gamma_and_optional_alpha():
    default = build_loss({"name": "focal"})
    weighted = build_loss({"name": "focal", "gamma": 1.0, "alpha": [0.2, 0.5, 0.3]})

    assert isinstance(default, FocalLoss) and default.gamma == 2.0 and default.alpha is None
    assert weighted.gamma == 1.0 and weighted.alpha.tolist() == pytest.approx([0.2, 0.5, 0.3])


def test_unknown_loss_is_rejected():
    with pytest.raises(ValueError, match="loss.name"):
        build_loss({"name": "hinge"})


# ---- 项目配置中的方案 ----

def test_project_config_variants_build_the_intended_loss_and_schedule():
    config = load_config("configs/neu.toml")
    abl = load_ablation(config)
    epochs = config["classifier"]["epochs"]
    built = {
        name: (build_loss(v.loss), lr_sequence(v.schedule, epochs, config["classifier"]["lr"]))
        for name, v in abl.variants.items()
    }

    assert abl.model == "resnet18" and abl.seeds == (42, 43, 44) and epochs == 30
    for name in ("baseline", "step", "warmup_cosine"):
        assert type(built[name][0]) is nn.CrossEntropyLoss and built[name][0].label_smoothing == 0.0
    assert built["label_smoothing"][0].label_smoothing == 0.1
    assert isinstance(built["focal"][0], FocalLoss) and built["focal"][0].gamma == 2.0
    for name in ("baseline", "label_smoothing", "focal"):
        assert built[name][1] == [1e-4] * 30
    assert built["step"][1] == pytest.approx([1e-4] * 10 + [1e-5] * 10 + [1e-6] * 10, rel=1e-9)
    warmup = built["warmup_cosine"][1]
    assert warmup[:4] == pytest.approx([1e-5, 4e-5, 7e-5, 1e-4], rel=1e-9)
    assert warmup[3:] == pytest.approx([1e-4 * (1 + math.cos(math.pi * k / 27)) / 2 for k in range(27)], rel=1e-9)


def test_each_project_config_group_changes_only_one_factor():
    abl = load_ablation(load_config("configs/neu.toml"))
    lr_group, loss_group = abl.groups["lr"], abl.groups["loss"]

    assert lr_group.variants == ("baseline", "step", "warmup_cosine")
    assert loss_group.variants == ("baseline", "label_smoothing", "focal")
    assert len({json.dumps(abl.variants[v].loss) for v in lr_group.variants}) == 1
    assert len({json.dumps(abl.variants[v].schedule) for v in loss_group.variants}) == 1
    # 基线在两组中共用，只训练一次
    assert abl.select() == ["baseline", "step", "warmup_cosine", "label_smoothing", "focal"]
    assert abl.select(["loss"]) == ["baseline", "label_smoothing", "focal"]
    assert abl.select(["lr"], ["step"]) == ["step"]


def test_selecting_an_unknown_group_or_a_variant_outside_the_groups_is_rejected():
    abl = load_ablation(load_config("configs/neu.toml"))

    with pytest.raises(ValueError, match="未知的组"):
        abl.select(["optimizer"])
    with pytest.raises(ValueError, match="不在所选的组中"):
        abl.select(["lr"], ["focal"])


# ---- 收敛指标 ----

def test_convergence_stats_from_history():
    history = pd.DataFrame({
        "epoch": [1, 2, 3, 4, 5],
        "val_acc": [0.90, 0.995, 0.98, 1.0, 1.0],
        "val_nll": [0.5, 0.05, 0.08, 0.01, 0.02],
        "val_loss": [0.6, 0.3, 0.32, 0.2, 0.21],
        "seconds": [20.0, 5.0, 5.2, 4.8, 5.1],
    })

    stats = convergence_stats(history, threshold=0.99, tail_epochs=3)

    assert stats == pytest.approx({
        "epoch_to_threshold": 2, "epoch_stable": 4, "epoch_to_perfect": 4,
        "min_val_nll": 0.01, "min_val_nll_epoch": 4, "final_val_nll": 0.02,
        "min_val_loss": 0.2, "val_acc_tail_mean": (0.98 + 1.0 + 1.0) / 3, "val_acc_tail_min": 0.98,
        "sec_per_epoch": 5.1, "epochs": 5,
    })


@pytest.mark.parametrize("val_acc, stable", [([0.995, 0.999, 1.0], 1), ([0.5, 0.995, 0.98], None)])
def test_stable_epoch_is_the_first_epoch_from_which_accuracy_stays_above_the_threshold(val_acc, stable):
    history = pd.DataFrame({"epoch": [1, 2, 3], "val_acc": val_acc, "val_nll": [1.0, 0.5, 0.4],
                            "val_loss": [1.0, 0.5, 0.4], "seconds": [1.0, 1.0, 1.0]})

    assert convergence_stats(history, threshold=0.99, tail_epochs=10)["epoch_stable"] == stable


def test_epoch_metrics_are_none_when_never_reached():
    history = pd.DataFrame({"epoch": [1, 2], "val_acc": [0.5, 0.9], "val_nll": [1.0, 0.5],
                            "val_loss": [1.0, 0.5], "seconds": [1.0, 1.0]})

    stats = convergence_stats(history, threshold=0.99, tail_epochs=10)

    assert stats["epoch_to_threshold"] is None and stats["epoch_stable"] is None and stats["epoch_to_perfect"] is None


# ---- 命令行运行（CPU、合成图片、小网络） ----

CONFIG = """
cls_dir = "{root}/NEU-CLS"
det_dir = "{root}/NEU-DET"
results_dir = "{results}"
split_seed = 42

[classifier]
models = ["resnet18"]
epochs = 3
batch_size = 32
lr = 1e-2
weight_decay = 1e-4
num_workers = 0
seed = 0
amp = true

[ablation]
model = "resnet18"
seeds = [0, 1]
val_acc_threshold = 0.5
tail_epochs = 2

[ablation.groups.lr]
label = "学习率调度"
variants = ["baseline", "step"]

[ablation.groups.loss]
label = "损失函数"
variants = ["baseline", "focal"]

[ablation.variants.baseline]
label = "基线"
schedule = {{ name = "fixed" }}
loss = {{ name = "cross_entropy" }}

[ablation.variants.step]
label = "StepLR"
schedule = {{ name = "step", step_size = 1, gamma = 0.1 }}
loss = {{ name = "cross_entropy" }}

[ablation.variants.focal]
label = "Focal"
schedule = {{ name = "fixed" }}
loss = {{ name = "focal" }}
"""


def tiny_classifier(name: str, num_classes: int) -> nn.Module:
    """代替 ResNet-18：不下载预训练权重，CPU 上很快。"""
    return nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(12, num_classes))


@pytest.fixture
def small_run(neu_root, write_neu, tmp_path, monkeypatch):
    write_neu(n_per_class=20)
    monkeypatch.setattr(ablation, "build_classifier", tiny_classifier)
    path = tmp_path / "neu.toml"
    path.write_text(CONFIG.format(root=neu_root.as_posix(), results=(tmp_path / "results").as_posix()), encoding="utf-8")
    return path, tmp_path / "results" / "ablation"


def test_command_line_run_trains_each_variant_once_per_seed_and_summarizes_both_groups(small_run):
    config, root = small_run

    main(["--config", str(config), "--device", "cpu"])

    # 基线在两组中共用：3 个方案 × 2 个种子 = 6 次运行
    assert sorted(p.parent.relative_to(root / "runs").as_posix() for p in root.glob("runs/*/*/metrics.json")) == [
        "baseline/seed0", "baseline/seed1", "focal/seed0", "focal/seed1", "step/seed0", "step/seed1"]
    history = pd.read_csv(root / "runs" / "step" / "seed0" / "history.csv")
    assert list(history.columns) == ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_nll", "lr", "seconds"]
    assert history["lr"].tolist() == pytest.approx([1e-2, 1e-3, 1e-4])
    focal = pd.read_csv(root / "runs" / "focal" / "seed0" / "history.csv")
    assert (focal["val_loss"] < focal["val_nll"]).all()  # Focal Loss 小于同一组 logits 的交叉熵

    metrics = json.loads((root / "runs" / "focal" / "seed1" / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["variant"], metrics["seed"], metrics["n_samples"]) == ("focal", 1, 18)
    assert metrics["config"]["seed"] == 1 and metrics["loss"] == {"name": "focal"}
    assert metrics["n_misclassified"] == len(metrics["misclassified"]) == round((1 - metrics["accuracy"]) * 18)

    for group, variants in (("lr", ["baseline", "step"]), ("loss", ["baseline", "focal"])):
        for name in ("runs.csv", "summary.csv", "curves.png"):
            assert (root / group / name).exists(), (group, name)
        runs = pd.read_csv(root / group / "runs.csv")
        summary = pd.read_csv(root / group / "summary.csv")
        assert summary["variant"].tolist() == variants and summary["n_seeds"].tolist() == [2, 2]
        for col in ("accuracy", "macro_f1", "min_val_nll", "sec_per_epoch"):
            by_variant = runs.groupby("variant", sort=False)[col]
            assert summary[f"{col}_mean"].tolist() == pytest.approx(by_variant.mean().tolist())
            assert summary[f"{col}_std"].tolist() == pytest.approx(by_variant.std().tolist())
    lr_runs, loss_runs = pd.read_csv(root / "lr" / "runs.csv"), pd.read_csv(root / "loss" / "runs.csv")
    pd.testing.assert_frame_equal(lr_runs[lr_runs["variant"] == "baseline"].reset_index(drop=True),
                                  loss_runs[loss_runs["variant"] == "baseline"].reset_index(drop=True))


def test_same_seed_reproduces_the_same_run(small_run):
    config, root = small_run

    main(["--config", str(config), "--device", "cpu", "--variant", "focal", "--seed", "0"])
    first = pd.read_csv(root / "runs" / "focal" / "seed0" / "history.csv")
    main(["--config", str(config), "--device", "cpu", "--variant", "focal", "--seed", "0"])
    second = pd.read_csv(root / "runs" / "focal" / "seed0" / "history.csv")

    columns = ["train_loss", "train_acc", "val_loss", "val_acc", "val_nll", "lr"]
    pd.testing.assert_frame_equal(first[columns], second[columns])


def test_partial_run_skips_incomplete_groups_until_all_runs_exist(small_run, capsys):
    config, root = small_run

    main(["--config", str(config), "--device", "cpu", "--group", "loss", "--seed", "0", "--epochs", "1"])

    assert sorted(p.parent.parent.name for p in root.glob("runs/*/*/metrics.json")) == ["baseline", "focal"]
    assert not (root / "lr").exists() and not (root / "loss").exists()  # 配置中的种子 1 还没跑
    assert "运行结果不全" in capsys.readouterr().out

    main(["--config", str(config), "--device", "cpu", "--group", "loss", "--seed", "1", "--epochs", "1"])
    main(["--config", str(config), "--summary-only"])

    assert (root / "loss" / "summary.csv").exists() and not (root / "lr").exists()


def test_warmup_longer_than_training_fails_before_reading_data(small_run):
    config, _ = small_run
    text = config.read_text(encoding="utf-8").replace(
        '{ name = "step", step_size = 1, gamma = 0.1 }', '{ name = "warmup_cosine", warmup_epochs = 3 }')
    config.write_text(text.replace('cls_dir = "', 'cls_dir = "missing/'), encoding="utf-8")

    with pytest.raises(SystemExit, match="warmup_epochs"):
        main(["--config", str(config), "--device", "cpu"])
