"""智能体层：诊断智能体（idam.agents.diagnosis_*）与质检智能体（工单 #15），大模型配置见 idam.llm。

- diagnosis_payload：诊断服务结果 → 交给大模型的 JSON（中文名、规则数值）
- diagnosis_tools：诊断智能体的工具（包装 DiagnosisService）与回放状态 ReplayContext
- diagnosis_report：诊断报告的固定字段 JSON、数字校验与模板文字、中文 Markdown 渲染
- diagnosis_agent：create_agent 构建的诊断智能体与系统提示
- diagnosis_acceptance：手工验收脚本的自动运行（python -m idam.agents.diagnosis_acceptance）
- grounding：核对大模型文字中的数字是否有来源、结论是否与诊断服务一致（诊断报告、对话回答与验收共用）
"""
