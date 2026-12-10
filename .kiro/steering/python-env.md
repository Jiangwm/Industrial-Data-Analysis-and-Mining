# Python 环境

本项目统一使用 conda 虚拟环境 `agents`（Python 3.12，路径 `C:\Users\Jiangwm\.conda\envs\agents`）。

- 运行脚本、测试、安装依赖时一律在该环境中执行，例如：
  - `conda run -n agents python <script>.py`
  - `conda run -n agents python -m pip install <pkg>`
- 不要使用系统 Python（3.13）或 base 环境。
- 依赖清单维护在根目录 `requirements.txt`；新增依赖时同步更新该文件。
- PyTorch 需要 CUDA 版本（本机 RTX 4070 Laptop，8 GB 显存），从 PyTorch 官方 CUDA wheel 索引安装，不要装 CPU 版。当前为 `torch 2.14.1+cu126`（驱动 560.94 最高支持 CUDA 12.6）；升级驱动前不要换到 cu130/cu132 构建。
- `openai` 保持 1.x：环境中已有的 `camel-ai`、`hello-agents` 依赖 `openai<2`。安装新包后运行 `conda run -n agents python -m pip check`，确认没有把 openai、torch 升级掉。
