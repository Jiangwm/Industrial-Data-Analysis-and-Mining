"""大模型配置：诊断智能体与质检智能体共用，切换模型供应商（任何 OpenAI 兼容接口）时只改配置。

配置项先读环境变量，没有时再读项目根目录的 .env（.env 不覆盖已有的环境变量；模板见 .env.example，.env 不纳入 git）：

    IDAM_LLM_BASE_URL     接口地址，默认 https://api.deepseek.com
    IDAM_LLM_MODEL        模型名，默认 deepseek-chat
    IDAM_LLM_API_KEY      API key；未设置或为空时使用 DEEPSEEK_API_KEY
    IDAM_LLM_TEMPERATURE  可选，默认 0.2
    IDAM_LLM_TIMEOUT      可选，单次请求的超时（秒），默认 60
    IDAM_LLM_DOTENV       可选，只能用环境变量设置：改读这个 .env 文件（如测试中指向不存在的文件，不读项目的 .env）

key 只保存在 LLMSettings.api_key 中（不出现在 repr 里），不写入日志或结果文件。
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import dotenv_values

from idam.config import PROJECT_ROOT

ENV_BASE_URL = "IDAM_LLM_BASE_URL"
ENV_MODEL = "IDAM_LLM_MODEL"
ENV_API_KEY = "IDAM_LLM_API_KEY"
ENV_FALLBACK_API_KEY = "DEEPSEEK_API_KEY"
ENV_TEMPERATURE = "IDAM_LLM_TEMPERATURE"
ENV_TIMEOUT = "IDAM_LLM_TIMEOUT"
ENV_DOTENV = "IDAM_LLM_DOTENV"

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TIMEOUT = 60.0
MAX_RETRIES = 2

DOTENV_PATH = PROJECT_ROOT / ".env"

KEY_SETUP_HINT = (
    f"复制项目根目录的 .env.example 为 .env 并填写 {ENV_API_KEY}，或设置环境变量 {ENV_API_KEY} / {ENV_FALLBACK_API_KEY}"
)


def missing_key_message(effect: str = "", restart: bool = False) -> str:
    """没有 key 时的中文提示（命令行、首页与诊断页共用）。

    Args:
        effect: 对调用方的影响，放在配置方法之前，如“对话不可用。”。
        restart: 是否提示配置后重启应用（Streamlit 界面用）。
    """
    return f"未找到大模型 API key：{effect}请{KEY_SETUP_HINT}{'，然后重启应用' if restart else ''}。"


MISSING_KEY_MESSAGE = missing_key_message()


def message_text(content) -> str:
    """LangChain 消息的 content（字符串，或文本片段与其他片段的列表）→ 纯文本。"""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") if isinstance(part, Mapping) else str(part) for part in content)


class LLMConfigError(RuntimeError):
    """大模型配置缺失或不合法。"""


@dataclass(frozen=True)
class LLMSettings:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str | None = field(default=None, repr=False)
    api_key_source: str | None = None  # 提供 key 的变量名（IDAM_LLM_API_KEY 或 DEEPSEEK_API_KEY），不含 key 本身
    temperature: float = DEFAULT_TEMPERATURE
    timeout: float = DEFAULT_TIMEOUT

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    def require_api_key(self) -> str:
        """返回 key；没有 key 时抛出 LLMConfigError（中文提示）。"""
        if not self.api_key:
            raise LLMConfigError(MISSING_KEY_MESSAGE)
        return self.api_key


def _number(name: str, raw: str | None, default: float) -> float:
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise LLMConfigError(f"{name} 应为数字，实际为 {raw!r}") from None
    if value < 0:
        raise LLMConfigError(f"{name} 不能为负数，实际为 {raw!r}")
    return value


def load_llm_settings(environ: Mapping[str, str] | None = None, dotenv_path: str | Path | None = None) -> LLMSettings:
    """读取大模型配置，不检查 key 是否存在（需要 key 时用 require_api_key 或 create_chat_model）。

    Args:
        environ: 环境变量，默认 os.environ。
        dotenv_path: .env 文件；不给出时取 environ 中的 IDAM_LLM_DOTENV，再没有时为项目根目录的 .env。
            文件不存在时忽略。只读取文件，不改动 os.environ；同名变量以 environ 为准。
    """
    environ = os.environ if environ is None else environ
    if dotenv_path is None:
        dotenv_path = (environ.get(ENV_DOTENV) or "").strip() or DOTENV_PATH
    path = Path(dotenv_path)
    file_values = dotenv_values(path) if path.is_file() else {}

    def read(name: str) -> str | None:
        for source in (environ, file_values):
            value = source.get(name)
            if value is not None and value.strip():
                return value.strip()
        return None

    api_key, source = None, None
    for name in (ENV_API_KEY, ENV_FALLBACK_API_KEY):
        api_key = read(name)
        if api_key:
            source = name
            break
    timeout = _number(ENV_TIMEOUT, read(ENV_TIMEOUT), DEFAULT_TIMEOUT)
    if timeout == 0:
        raise LLMConfigError(f"{ENV_TIMEOUT} 应为正数")
    return LLMSettings(
        base_url=read(ENV_BASE_URL) or DEFAULT_BASE_URL,
        model=read(ENV_MODEL) or DEFAULT_MODEL,
        api_key=api_key,
        api_key_source=source,
        temperature=_number(ENV_TEMPERATURE, read(ENV_TEMPERATURE), DEFAULT_TEMPERATURE),
        timeout=timeout,
    )


def create_chat_model(settings: LLMSettings | None = None, **kwargs):
    """按配置创建 langchain-openai 的 ChatOpenAI（OpenAI 兼容接口）。kwargs 原样传给 ChatOpenAI。

    Raises:
        LLMConfigError: 没有 key，或配置不合法。
    """
    from langchain_openai import ChatOpenAI  # 推迟导入：只读配置（如界面显示配置状态）时不必加载

    settings = load_llm_settings() if settings is None else settings
    params = {
        "model": settings.model,
        "base_url": settings.base_url,
        "api_key": settings.require_api_key(),
        "temperature": settings.temperature,
        "timeout": settings.timeout,
        "max_retries": MAX_RETRIES,
    }
    return ChatOpenAI(**(params | kwargs))
