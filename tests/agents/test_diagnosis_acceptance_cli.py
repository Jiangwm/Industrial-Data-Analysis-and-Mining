"""诊断验收脚本的命令行：划分方案可用 --split 覆盖配置，轴承不是该方案的测试轴承时在调用大模型之前报错。

验收本身（真实大模型）以手工运行为准（docs/acceptance/diagnosis_agent.md）。
"""

import pytest

from idam.agents.diagnosis_acceptance import main


def test_bearing_must_be_a_test_bearing_of_the_configured_split(clean_llm_env):
    with pytest.raises(SystemExit, match="Bearing2_3 不是 within_bearing_time 的测试轴承"):
        main(["--bearing", "Bearing2_3"])


def test_split_option_overrides_the_configured_split(clean_llm_env):
    # Bearing1_3 是 within_bearing_time 的测试轴承，在 fixed_bearing_c12 中是训练轴承
    with pytest.raises(SystemExit, match="Bearing1_3 不是 fixed_bearing_c12 的测试轴承"):
        main(["--split", "fixed_bearing_c12", "--bearing", "Bearing1_3"])
    # 通过了轴承检查，下一步因没有大模型 key 退出
    with pytest.raises(SystemExit, match="未找到大模型 API key"):
        main(["--split", "fixed_bearing_c12", "--bearing", "Bearing2_3"])


def test_unknown_split_is_rejected(clean_llm_env, capsys):
    with pytest.raises(SystemExit):
        main(["--split", "no_such_split"])
    assert "no_such_split" in capsys.readouterr().err
