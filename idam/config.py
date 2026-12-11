"""项目路径与配置文件读取。"""

from pathlib import Path
import tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


def project_path(path: str | Path) -> Path:
    """相对路径按项目根目录解析，绝对路径原样返回。"""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path) -> dict:
    with open(project_path(path), "rb") as f:
        return tomllib.load(f)
