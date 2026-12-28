# AGENTS.md

工业数据分析与挖掘综合实训仓库：XJTU-SY 轴承振动数据（故障分类、RUL 预测）与 NEU 钢材表面缺陷数据（分类、检测），以及在其上构建的设备运维诊断智能体和视觉质检智能体。项目总览见 `README.md`，数据集说明见 `docs/XJTU-SY/` 与 `docs/NEU/`。

## Python 环境

统一使用 conda 环境 `agents`（Python 3.12）：`conda run -n agents python <script>.py`。依赖清单在 `requirements.txt`，PyTorch 为 CUDA 12.6 构建，详见 `.kiro/steering/python-env.md`。

命令一律在 PowerShell 7（`pwsh`）中执行，不用 Windows PowerShell 5.1；派生子代理时同样要求。详见 `.kiro/steering/shell.md`。

## 实训报告

报告模板在 `docs/report/实训报告.md`，每日记录模板在 `docs/report/daily/每日记录模板.md`。完成工单时，须同步更新报告对应章节（实现过程、实验结果、图表），并在报告附录 A“工单完成记录”中登记。报告引用的图片放在 `docs/report/figures/`，数字取自 `results/` 下的指标文件。

## Agent skills

### Issue tracker

Issues 记录在 GitHub Issues（Jiangwm/Industrial-Data-Analysis-and-Mining），用 `gh` CLI 操作。See `docs/agents/issue-tracker.md`.

### Triage labels

使用默认的五个标签：needs-triage、needs-info、ready-for-agent、ready-for-human、wontfix。See `docs/agents/triage-labels.md`.

### Domain docs

Single-context：根目录 `GLOSSARY.md` + `docs/adr/`。See `docs/agents/domain.md`.
