"""共用的大模型配置（idam.llm）：读环境变量与 .env、key 回退到 DEEPSEEK_API_KEY、缺 key 时的中文报错。

所有 key 都是测试中编造的占位字符串。
"""

from pathlib import Path
import re

import pytest

from idam.config import PROJECT_ROOT
from idam.llm import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_DOTENV,
    ENV_FALLBACK_API_KEY,
    ENV_MODEL,
    ENV_TEMPERATURE,
    ENV_TIMEOUT,
    LLMConfigError,
    create_chat_model,
    load_llm_settings,
    message_text,
    missing_key_message,
)


def test_reads_all_settings_from_environment(clean_llm_env, monkeypatch):
    monkeypatch.setenv(ENV_BASE_URL, "https://llm.example.test/v1")
    monkeypatch.setenv(ENV_MODEL, "demo-model")
    monkeypatch.setenv(ENV_API_KEY, "test-idam-key")
    monkeypatch.setenv(ENV_TEMPERATURE, "0.5")
    monkeypatch.setenv(ENV_TIMEOUT, "12")
    s = load_llm_settings()
    assert (s.base_url, s.model, s.api_key, s.api_key_source) == ("https://llm.example.test/v1", "demo-model", "test-idam-key", ENV_API_KEY)
    assert (s.temperature, s.timeout) == (0.5, 12.0)


def test_defaults_when_only_a_key_is_set(clean_llm_env, monkeypatch):
    monkeypatch.setenv(ENV_API_KEY, "test-idam-key")
    s = load_llm_settings()
    assert (s.base_url, s.model, s.temperature, s.timeout) == (DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_TEMPERATURE, DEFAULT_TIMEOUT)


def test_key_falls_back_to_deepseek_api_key(clean_llm_env, monkeypatch):
    monkeypatch.setenv(ENV_FALLBACK_API_KEY, "test-deepseek-key")
    s = load_llm_settings()
    assert (s.api_key, s.api_key_source) == ("test-deepseek-key", ENV_FALLBACK_API_KEY)


def test_idam_key_takes_precedence_and_empty_value_counts_as_unset(clean_llm_env, monkeypatch):
    monkeypatch.setenv(ENV_FALLBACK_API_KEY, "test-deepseek-key")
    monkeypatch.setenv(ENV_API_KEY, "test-idam-key")
    assert load_llm_settings().api_key == "test-idam-key"
    monkeypatch.setenv(ENV_API_KEY, "  ")
    assert load_llm_settings().api_key == "test-deepseek-key"


def test_dotenv_is_read_without_overriding_environment(clean_llm_env, monkeypatch):
    clean_llm_env.write_text(
        f"{ENV_MODEL}=model-from-file\n{ENV_BASE_URL}=https://file.example.test\n{ENV_API_KEY}=\n"
        f"{ENV_FALLBACK_API_KEY}=test-file-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(ENV_MODEL, "model-from-env")
    s = load_llm_settings(dotenv_path=clean_llm_env)
    assert s.model == "model-from-env"                      # 环境变量优先
    assert s.base_url == "https://file.example.test"        # 环境中没有时取 .env
    assert (s.api_key, s.api_key_source) == ("test-file-key", ENV_FALLBACK_API_KEY)  # .env 中 IDAM key 为空时回退
    import os
    assert ENV_BASE_URL not in os.environ                   # 只读取文件，不改动环境变量


def test_dotenv_location_can_be_set_by_environment(tmp_path):
    dotenv = tmp_path / "other.env"
    dotenv.write_text(f"{ENV_API_KEY}=test-file-key\n", encoding="utf-8")
    assert load_llm_settings(environ={ENV_DOTENV: str(dotenv)}).api_key == "test-file-key"
    assert load_llm_settings(environ={ENV_DOTENV: str(tmp_path / "missing.env")}).api_key is None
    # 显式给出的 dotenv_path 优先
    assert load_llm_settings(environ={ENV_DOTENV: str(tmp_path / "missing.env")}, dotenv_path=dotenv).api_key == "test-file-key"


def test_explicit_environ_and_dotenv_path(tmp_path):
    dotenv = tmp_path / "custom.env"
    dotenv.write_text(f"{ENV_API_KEY}=test-file-key\n", encoding="utf-8")
    s = load_llm_settings(environ={ENV_MODEL: "m"}, dotenv_path=dotenv)
    assert (s.model, s.api_key) == ("m", "test-file-key")


def test_missing_key_raises_a_clear_chinese_error(clean_llm_env):
    s = load_llm_settings()
    assert not s.has_api_key and s.api_key_source is None
    with pytest.raises(LLMConfigError) as e:
        s.require_api_key()
    message = str(e.value)
    assert "未找到大模型 API key" in message and ENV_API_KEY in message and ENV_FALLBACK_API_KEY in message
    assert ".env.example" in message
    with pytest.raises(LLMConfigError):
        create_chat_model()


def test_missing_key_message_for_the_pages():
    message = missing_key_message("对话不可用。", restart=True)
    assert message.startswith("未找到大模型 API key：对话不可用。请") and message.endswith("然后重启应用。")
    assert ENV_API_KEY in message and ENV_FALLBACK_API_KEY in message and ".env.example" in message
    assert "重启" not in missing_key_message()


def test_message_text_joins_text_parts():
    assert message_text("回答") == "回答"
    assert message_text([{"type": "text", "text": "第一段"}, {"type": "image_url"}, "第二段"]) == "第一段第二段"


@pytest.mark.parametrize("name, value", [(ENV_TEMPERATURE, "warm"), (ENV_TIMEOUT, "-1"), (ENV_TIMEOUT, "0")])
def test_invalid_numbers_raise(clean_llm_env, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(LLMConfigError, match=name):
        load_llm_settings()


def test_key_is_not_shown_in_repr(clean_llm_env, monkeypatch):
    monkeypatch.setenv(ENV_API_KEY, "test-secret-value")
    assert "test-secret-value" not in repr(load_llm_settings())


def test_create_chat_model_returns_configured_chat_openai(clean_llm_env, monkeypatch):
    from langchain_openai import ChatOpenAI

    monkeypatch.setenv(ENV_FALLBACK_API_KEY, "test-deepseek-key")
    monkeypatch.setenv(ENV_TEMPERATURE, "0")
    llm = create_chat_model()
    assert isinstance(llm, ChatOpenAI)
    assert (llm.model_name, llm.openai_api_base, llm.temperature, llm.request_timeout) == (
        DEFAULT_MODEL, DEFAULT_BASE_URL, 0.0, DEFAULT_TIMEOUT,
    )
    assert llm.openai_api_key.get_secret_value() == "test-deepseek-key"
    assert "test-deepseek-key" not in repr(llm)


def test_dotenv_is_git_ignored_and_example_has_no_key():
    ignored = {line.strip() for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
    assert ".env" in ignored or "/.env" in ignored
    example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    values = dict(re.findall(r"(?m)^[ \t]*([A-Z_]+)[ \t]*=[ \t]*(.*?)[ \t]*$", example))
    for name in (ENV_BASE_URL, ENV_MODEL, ENV_API_KEY):
        assert name in values
    assert values[ENV_API_KEY] == ""  # 模板中不放任何 key


def test_connection_settings_are_only_defined_in_the_shared_module():
    """接口地址、模型名只作为 idam/llm.py 的默认值出现；代码中没有写死的 key。"""
    files = [*Path(PROJECT_ROOT / "idam").rglob("*.py"), *Path(PROJECT_ROOT / "app").rglob("*.py")]
    offenders = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if path.name != "llm.py" and ("api.deepseek.com" in text or '"deepseek-chat"' in text):
            offenders.append(path.name)
        if re.search(r"sk-[A-Za-z0-9]{16,}", text):
            offenders.append(path.name)
    assert offenders == []
