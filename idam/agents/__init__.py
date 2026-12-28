"""智能体层：诊断智能体（idam.agents.diagnosis_*）与质检智能体（idam.agents.quality_*），大模型配置见 idam.llm。

- diagnosis_payload：诊断服务结果 → 交给大模型的 JSON（中文名、规则数值）
- diagnosis_tools：诊断智能体的工具（包装 DiagnosisService）与回放状态 ReplayContext
- diagnosis_report：诊断报告的固定字段 JSON、数字校验与模板文字、中文 Markdown 渲染
- diagnosis_agent：create_agent 构建的诊断智能体与系统提示
- diagnosis_acceptance：诊断智能体手工验收脚本的自动运行（python -m idam.agents.diagnosis_acceptance）
- quality_tools：质检智能体的工具（包装 QualityService 的处理下一批与只读查询、工艺文件检索）
- quality_agent：create_agent 构建的质检智能体、系统提示与对话回答的核对
- quality_ui：质检页的图表与表格
- quality_acceptance：质检智能体手工验收脚本的自动运行（python -m idam.agents.quality_acceptance）
- grounding：核对大模型文字中的数字是否有来源、结论是否与诊断服务一致（两个智能体、诊断报告与验收共用）
- turns：一轮问答的运行与工具调用记录（两个智能体共用）
- jsonutil：工具输出的 JSON 写法（浮点数四舍五入，两个智能体的工具共用）
- chat_ui：诊断页与质检页共用的对话区（Streamlit）
- acceptance：验收的检查项、对话记录写法、系统提示的记录与结果文件的写出（两个验收脚本共用）
"""
