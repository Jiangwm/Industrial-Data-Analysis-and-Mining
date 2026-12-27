"""工业智能体演示应用（Streamlit 多页应用）的首页。

在项目根目录、conda 环境 agents 中启动：
    python -m streamlit run app/Home.py
页面放在 app/pages/ 下，按文件名前缀的数字排序：1_诊断.py（诊断智能体），质检页由工单 #15 补充。
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 从任意目录启动时也能导入 idam
    sys.path.insert(0, str(ROOT))

import streamlit as st

from idam.llm import LLMConfigError, load_llm_settings, missing_key_message

st.set_page_config(page_title="工业数据分析与挖掘综合实训", page_icon="🏭", layout="wide")

st.title("工业数据分析与挖掘综合实训：工业智能体")
st.markdown(
    "在轴承振动数据与钢材表面缺陷模型之上构建的两个对话式智能体。智能体先调用工具取得计算结果，大模型负责组织语言和给出建议：\n"
    "- **诊断报告**的数字与类别字段由代码从诊断服务填入；大模型只撰写结论、判断依据与处置建议，"
    "文字中的数字或结论找不到来源、与诊断服务矛盾时，该段改用模板文字。\n"
    "- **对话回答**由大模型根据本轮的工具结果撰写，不能保证完全正确。代码按关键词规则核对其中的数字与结论，"
    "发现没有来源的数字或与诊断服务矛盾的说法时，在回答下方给出提示（不拦截回答）。"
)

st.subheader("页面")
st.page_link("pages/1_诊断.py", label="诊断智能体", icon="🛠️")
st.markdown(
    "- **诊断智能体**：选择测试**轴承**，按时间顺序回放**快照**；查看**异常**分数曲线与最新**诊断报告**"
    "（**失效部位**、**剩余寿命**、风险等级与处置建议），并用自然语言提问。\n"
    "- **质检智能体**：质检页由工单 #15 补充。"
)

st.subheader("大模型配置")
try:
    settings = load_llm_settings()
except LLMConfigError as e:
    st.error(str(e))
else:
    st.markdown(f"- 接口地址：`{settings.base_url}`\n- 模型：`{settings.model}`")
    if settings.has_api_key:
        st.success(f"已找到 API key（来自 {settings.api_key_source}）。")
    else:
        st.warning(missing_key_message("回放、异常分数曲线和诊断报告的数据部分照常可用，对话不可用。", restart=True))
