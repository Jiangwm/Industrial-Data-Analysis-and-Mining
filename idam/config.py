"""项目路径与配置文件读取。"""

from pathlib import Path
import tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(path: str | Path) -> Path:
    """相对路径按项目根目录解析，绝对路径原样返回。"""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relative(path: str | Path) -> str:
    """项目内的路径 → 相对项目根目录的 POSIX 路径（写入结果文件用）；项目外的路径原样返回。"""
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def load_config(path: str | Path) -> dict:
    with open(project_path(path), "rb") as f:
        return tomllib.load(f)
