# AGENTS.md

工业数据分析与挖掘综合实训仓库：XJTU-SY 轴承振动数据（故障分类、RUL 预测）与 NEU 钢材表面缺陷数据（分类、检测），以及在其上构建的设备运维诊断智能体和视觉质检智能体。项目总览见 `README.md`，数据集说明见 `docs/XJTU-SY/` 与 `docs/NEU/`。

## Python 环境

统一使用 conda 环境 `agents`（Python 3.12）：`conda run -n agents python <script>.py`。依赖清单在 `requirements.txt`，PyTorch 为 CUDA 12.6 构建，详见 `.kiro/steering/python-env.md`。

## Agent skills

### Issue tracker

Issues 记录在 GitHub Issues（Jiangwm/Industrial-Data-Analysis-and-Mining），用 `gh` CLI 操作。See `docs/agents/issue-tracker.md`.

### Triage labels

使用默认的五个标签：needs-triage、needs-info、ready-for-agent、ready-for-human、wontfix。See `docs/agents/triage-labels.md`.

### Domain docs

Single-context：根目录 `GLOSSARY.md` + `docs/adr/`。See `docs/agents/domain.md`.
