"""按轴承留一时各折模型文件的命名与查找，剩余寿命模型（idam.bearing.train_rul）与异常检测模型（idam.bearing.diagnosis）共用。

只训练一个模型时文件名为 model.joblib；按轴承留一时第 held_out 折为 model_<held_out>.joblib。
"""

from pathlib import Path

SINGLE_MODEL_FILE = "model.joblib"


def model_file(held_out: str | None) -> str:
    """留出 held_out 的那一折的模型文件名；held_out 为 None（只训练一个模型）时为 model.joblib。"""
    return SINGLE_MODEL_FILE if held_out is None else f"model_{held_out}.joblib"


def fold_model_path(model_dir: Path, bearing_id: str, kind: str = "模型", hint: str = "") -> Path:
    """预测 bearing_id 时应加载的模型：按轴承留一训练时为留出它的那一折，否则为 model.joblib。

    Args:
        kind: 报错信息中的模型名称，如“剩余寿命模型”。
        hint: 报错信息末尾的补充说明，如生成模型的命令。

    Raises:
        FileNotFoundError: 两者都不存在，例如按轴承留一训练后预测一个不在任何一折中的轴承。
    """
    model_dir = Path(model_dir)
    for path in (model_dir / model_file(bearing_id), model_dir / SINGLE_MODEL_FILE):
        if path.exists():
            return path
    message = f"{model_dir} 中没有可用于 {bearing_id} 的{kind}（{model_file(bearing_id)} 或 {SINGLE_MODEL_FILE}）"
    raise FileNotFoundError(f"{message}，{hint}" if hint else message)


def remove_stale_models(model_dir: Path, keep: set[str]) -> None:
    """删除上次以另一种训练方式留下的模型文件，避免 fold_model_path 找到它们。"""
    model_dir = Path(model_dir)
    for path in [model_dir / SINGLE_MODEL_FILE, *model_dir.glob("model_Bearing*.joblib")]:
        if path.exists() and path.name not in keep:
            path.unlink()
