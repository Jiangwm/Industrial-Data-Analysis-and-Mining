# Industrial-Data-Analysis-and-Mining

工业数据分析与挖掘综合实训仓库，围绕两类典型工业数据场景展开探索分析与算法建模：
- **一维时序振动信号（PHM / 故障诊断与 RUL 预测）**：西安交通大学–昇阳科技 **XJTU-SY** 滚动轴承加速寿命试验数据集
- **二维工业视觉图像（表面缺陷分类与目标检测）**：东北大学 **NEU-CLS** 与 **NEU-DET** 热轧带钢表面缺陷数据集

---

## 仓库目录结构

```text
Industrial-Data-Analysis-and-Mining/
├── README.md                  # 项目总览与文档/数据索引
├── requirements.txt           # Python 依赖环境
├── pyproject.toml             # 项目包 idam 与 pytest 配置
├── idam/                      # 项目源码包（可复用逻辑）
│   ├── llm.py                 # 两个智能体共用的大模型配置（读 .env / 环境变量）
│   ├── agents/                # 诊断智能体与质检智能体：工具、对话核对、诊断报告生成与渲染、界面图表、验收脚本
│   ├── bearing/               # XJTU-SY：元数据、快照特征表、划分方案、包络谱、导出命令
│   └── neu/                   # NEU：缺陷类别、共用划分表、分类数据与模型、训练与对照实验命令、探索绘图、YOLO 转换与检测器、质检服务（quality/）、工艺文件 RAG（rag/）
├── configs/                   # 配置文件（bearing.toml、neu.toml：数据目录、划分方案、训练超参数）
├── app/                       # Streamlit 多页应用：Home.py 首页，pages/1_诊断.py 诊断页，pages/2_质检.py 质检页
├── scripts/                   # 一键启动应用：start_app.ps1（PowerShell）、start_app.bat（双击运行）
├── .env.example               # 大模型配置模板（复制为 .env 后填写 key；.env 不纳入 Git）
├── notebooks/                 # 探索分析 notebook（只调用 idam 中的函数）
├── tests/                     # pytest 测试，测试数据在临时目录中生成
├── results/                   # 特征表、模型、指标与图表输出（已在 .gitignore 中忽略）
├── docs/                      # 数据集元数据说明与建模实操指南（纳入 Git 管理）
│   ├── XJTU-SY/               # XJTU-SY 滚动轴承数据集文档（4 篇）
│   ├── NEU/                   # NEU-CLS & NEU-DET 表面缺陷数据集文档（3 篇）
│   ├── process/               # 工艺文件：每个缺陷类别一份（6 篇），实训自编的教学材料，不是权威工艺标准
│   ├── report/                # 实训报告（实训报告.md）、报告图片、验收对话记录与每日记录模板
│   └── demo/                  # 分组汇报的演示脚本（汇报演示脚本.md）
└── datasets/                  # 本地实验数据目录（已在 .gitignore 中忽略）
    ├── XJTU-SY/               # 择取工况 1（35Hz12kN）全寿命振动数据，约 774.7 MB
    └── NEU-DET/               # 包含 NEU-CLS 与 NEU-DET 两套视觉数据，约 102.0 MB
```

---

## 代码运行

在项目根目录、conda 环境 `agents` 中运行：

```powershell
# 运行全部测试
conda run -n agents python -m pytest

# 检查实训报告：引用的图片是否都在 docs/report/figures/、有没有未引用的图、图表编号是否重复或缺号
conda run -n agents python -m idam.report_check

# 导出轴承快照特征表到 results/bearing/snapshot_features_<划分方案>.csv
conda run -n agents python -m idam.bearing.export_features

# 拟合轴承特征预处理器（健康基线归一化 + 相关筛选 + PCA），写入 results/bearing/preprocessor_<划分方案>.joblib
conda run -n agents python -m idam.bearing.fit_preprocessor

# 训练随机森林 / SVM 失效部位分类基线，结果写入 results/bearing/cls/<划分方案>/
conda run -n agents python -m idam.bearing.train_classifier

# 在原始双通道波形上训练 1D-CNN 失效部位分类器（GPU），结果写入 results/bearing/cls/<划分方案>/cnn1d/，并更新同目录的 summary.csv
conda run -n agents python -m idam.bearing.train_cnn

# 训练随机森林 / GBR 剩余寿命回归，结果写入 results/bearing/rul/<划分方案>/
conda run -n agents python -m idam.bearing.train_rul

# 在 10 个连续快照的特征序列上训练 RNN / LSTM 失效部位分类器（GPU），结果写入 results/bearing/cls/<划分方案>/rnn/、lstm/，并更新同目录的 summary.csv
conda run -n agents python -m idam.bearing.train_rnn
conda run -n agents python -m idam.bearing.train_rnn --model lstm --epochs 5   # 只跑一个模型、快速试跑

# 在同样的特征序列上训练 LSTM 剩余寿命回归（GPU，按轴承留一，内层留一选 epoch，5 个随机种子集成），结果写入 results/bearing/rul/<划分方案>/lstm/
conda run -n agents python -m idam.bearing.train_rul_lstm

# 由各模型的指标文件生成分类、回归模型对比表与准确率对比图，写入 results/bearing/comparison/<划分方案>/
conda run -n agents python -m idam.bearing.compare_models

# 诊断服务（设置见 configs/bearing.toml 的 [diagnosis]，需先训练 svm 分类器与 random_forest 剩余寿命模型）
# 拟合 Isolation Forest（训练轴承前 10% 的快照），写入 results/bearing/diagnosis/<划分方案>/anomaly_detector/
conda run -n agents python -m idam.bearing.diagnosis fit
# 按时间顺序回放测试轴承并打印每步的诊断报告摘要，写入 replay_<轴承>.csv、summary.csv 与 anomaly_scores.png
conda run -n agents python -m idam.bearing.diagnosis replay Bearing1_3 --every 5
conda run -n agents python -m idam.bearing.diagnosis replay                       # 回放划分方案的全部测试轴承

# 导出 NEU 共用划分表到 results/neu/split.csv
conda run -n agents python -m idam.neu.export_split

# 在 NEU-CLS 上微调 ResNet-18 与 EfficientNet-B0（GPU），结果写入 results/neu/cls/
conda run -n agents python -m idam.neu.train_classifier
conda run -n agents python -m idam.neu.train_classifier --model resnet18 --epochs 5   # 只跑一个模型

# ResNet-18 学习率调度与损失函数对照实验（GPU，方案与种子见 configs/neu.toml 的 [ablation]），结果写入 results/neu/ablation/
conda run -n agents python -m idam.neu.ablation
conda run -n agents python -m idam.neu.ablation --group lr --variant step --seed 42   # 只跑一个组的一个方案、一个种子
conda run -n agents python -m idam.neu.ablation --summary-only                        # 不训练，由已有结果重新生成对比表与曲线

# 按共用划分表把 NEU-DET 的 VOC 标注转换为 YOLO 格式，写入 results/neu/yolo/（images/、labels/、data.yaml、counts.csv）
conda run -n agents python -m idam.neu.export_yolo

# 训练 YOLO11n（GPU，输入 416，超参数见 configs/neu.toml 的 [detector]），在测试集上评估 mAP、各类 AP 并测速，结果写入 results/neu/det/yolo11n/
# 训练前会自动重新生成 results/neu/yolo/；COCO 预训练权重 yolo11n.pt 首次运行时下载到 results/neu/det/pretrained/
conda run -n agents python -m idam.neu.train_detector
conda run -n agents python -m idam.neu.train_detector --epochs 3 --name try   # 快速试跑，输出到 results/neu/det/try/
conda run -n agents python -m idam.neu.train_detector --eval-only             # 不训练、不重新转换：用已有 best.pt 在已有的 results/neu/yolo/ 上重新评估与测速

# 质检服务（设置见 configs/neu.toml 的 [quality]，需先训练 YOLO11n）：把测试集 270 张图排给 4 个机台（3 号机台后半段集中出现划痕），
# 用 YOLO 逐批检测，写入 SQLite 的检测记录与缺陷预警（results/neu/quality/quality.db），并写出各机台统计、缺陷预警列表与看板图。
# 已建立工艺文件索引（下面的 rag build）时，每条缺陷预警附带关联工艺原因摘要；没有索引时摘要为空，并给出提示
conda run -n agents python -m idam.neu.quality run --reset   # 清空数据库后从头跑（GPU；没有 GPU 时加 --device cpu）；不加 --reset 时从已处理的件之后续跑
conda run -n agents python -m idam.neu.quality summary       # 只读打开数据库，打印各机台统计与缺陷预警，重新写出汇总文件

# 工艺文件 RAG（设置见 configs/neu.toml 的 [rag]）：docs/process/ 的 6 份工艺文件按节分块，用本地 bge-small-zh-v1.5 编码后写入 Chroma（results/neu/rag/chroma/）
# 第一次 build 时从 Hugging Face 下载模型到用户目录下的默认缓存（较慢时设置 HF_ENDPOINT=https://hf-mirror.com）；重复 build 结果相同
conda run -n agents python -m idam.neu.rag build
conda run -n agents python -m idam.neu.rag query "划痕一般是什么原因造成的？"                 # 检索前 3 块（-k、--defect-class、--section 可选）
conda run -n agents python -m idam.neu.rag eval                                             # 在 12 个问题上比较加与不加 bge 查询指令，写入 results/neu/rag/retrieval_eval.json
```

- 轴承数据探索与特征筛选见 `notebooks/bearing_eda.ipynb`（先运行 `fit_preprocessor`），NEU 数据探索见 `notebooks/neu_eda.ipynb`，图片同时保存到 `docs/report/figures/`。
- 划分方案在 `configs/bearing.toml` 的 `split` 中设置：只有工况 1 数据时用 `within_bearing_time`（同轴承内训练 20%~55%、测试 55%~70%）；只有工况 1、2 数据时可用 `fixed_bearing_c12`（固定轴承划分去掉工况 3 的轴承，只用来跑通流程，不设为默认，在命令后加 `--split fixed_bearing_c12`，ADR-0003）；补齐工况 2、3 后改为 `fixed_bearing`（ADR-0001 固定轴承划分）。也可用 `--split` 临时覆盖。
- 若 `conda run` 在打印中文输出时报 `UnicodeEncodeError: 'gbk'`，加上 `--no-capture-output`，如 `conda run --no-capture-output -n agents python -m pytest`。

### 智能体应用（Streamlit）

两个智能体共用 `idam/llm.py` 中的大模型配置：接口地址、模型名与 key 都从环境变量或项目根目录的 `.env` 读取（已有的同名环境变量优先），代码中不写死。首次使用时复制模板并填写 key：

```powershell
Copy-Item .env.example .env   # 在 .env 中填写 IDAM_LLM_API_KEY；留空时使用环境变量 DEEPSEEK_API_KEY
```

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `IDAM_LLM_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容接口地址；切换供应商时只改它和模型名 |
| `IDAM_LLM_MODEL` | `deepseek-chat` | 模型名 |
| `IDAM_LLM_API_KEY` | （空） | API key；未设置或为空时使用 `DEEPSEEK_API_KEY` |
| `IDAM_LLM_TEMPERATURE`、`IDAM_LLM_TIMEOUT` | `0.2`、`60` | 可选：采样温度、单次请求超时（秒） |
| `IDAM_LLM_DOTENV` | 项目根目录的 `.env` | 可选，只能用环境变量设置：改读另一个 `.env` 文件（测试中用它避开项目的 `.env`） |

`.env` 已在 `.gitignore` 中，不要把 key 写进其他文件。

#### 一键启动

在项目根目录双击 `scripts\start_app.bat`，或在 PowerShell 7 中运行下面的命令，然后在浏览器打开 http://localhost:8501（按 Ctrl+C 停止）：

```powershell
pwsh -ExecutionPolicy Bypass -File scripts\start_app.ps1                        # 启动应用
pwsh -ExecutionPolicy Bypass -File scripts\start_app.ps1 -CheckOnly             # 只检查 python 与下面的前置条件，不启动
pwsh -ExecutionPolicy Bypass -File scripts\start_app.ps1 -Port 8502 -Headless   # 换端口、不自动打开浏览器
```

- `start_app.bat` 有 PowerShell 7（`pwsh`）时用它运行 `start_app.ps1`，没有时改用 Windows PowerShell 5.1；参数原样传给 `start_app.ps1`（如 `start_app.bat -Port 8502 -Headless`）。没有安装 PowerShell 7 时，把上面命令中的 `pwsh` 换成 `powershell` 也能运行。
- 脚本按以下顺序查找 conda 环境 `agents` 的 python：环境变量 `IDAM_PYTHON`（python.exe 的完整路径）、已激活的 `agents` 环境、用户目录下 `.conda`、`miniconda3`、`anaconda3` 的 `envs\agents`（以及 `%LOCALAPPDATA%`、`%ProgramData%` 下的同名目录）、`conda env list`；都找不到时改用 `conda run --no-capture-output -n agents`。然后在项目根目录运行 `python -m streamlit run app/Home.py`。
- 启动前逐项报告缺少的前置条件（只说明 key 是否存在，不显示 key）。缺少时照常启动，相关功能在页面上给出提示。
- 脚本让应用只监听本机（`--server.address localhost`），同一网络中的其他电脑打不开页面：对话会用 `.env` 中的 key 调用大模型。确实需要从其他电脑访问时，在参数末尾加 `--server.address 0.0.0.0`。
- 脚本中的提示是英文：Windows PowerShell 5.1 按系统代码页读取没有 BOM 的 `.ps1` 文件，所以脚本只用 ASCII 字符。

不用脚本时，在项目根目录直接运行：

```powershell
conda activate agents
python -m streamlit run app/Home.py
# 不激活环境时：conda run --no-capture-output -n agents python -m streamlit run app/Home.py
# 或直接调用环境中的 python：C:\Users\<用户名>\.conda\envs\agents\python.exe -m streamlit run app/Home.py
```

**前置条件**（按顺序准备；命令在项目根目录、`agents` 环境中运行，各命令的说明见上面的“代码运行”）：

1. **数据**：`datasets/XJTU-SY/35Hz12kN/`（诊断页回放时读取原始快照）与 `datasets/NEU-DET/`（质检页读取测试集图片），见下文“二、`datasets/` 本地实验数据”。
2. **大模型 key**：复制 `.env.example` 为 `.env` 并填写 `IDAM_LLM_API_KEY`（或设置环境变量 `DEEPSEEK_API_KEY`），见上表。
3. **模型与索引**：

```powershell
# 诊断页（划分方案见 configs/bearing.toml 的 split）
python -m idam.bearing.fit_preprocessor     # 特征预处理器与健康基线 results/bearing/health_baselines_<划分方案>.csv
python -m idam.bearing.train_classifier     # 随机森林 / SVM 失效部位分类（诊断服务默认用 SVM）
python -m idam.bearing.train_rul            # 随机森林 / GBR 剩余寿命（诊断服务用随机森林）
python -m idam.bearing.diagnosis fit        # Isolation Forest 异常检测
# 质检页
python -m idam.neu.export_split             # NEU 共用划分表 results/neu/split.csv
python -m idam.neu.train_detector           # YOLO11n（GPU，约 24 min），权重 results/neu/det/yolo11n/weights/best.pt
python -m idam.neu.rag build                # 工艺文件索引 results/neu/rag/chroma/；第一次运行时下载 bge-small-zh-v1.5
```

`export_features`、1D-CNN、RNN / LSTM 与 LSTM 剩余寿命模型只用于报告中的模型对比，应用不需要。

**缺少前置条件时**：

| 缺少 | 仍可用 | 不可用 |
| :--- | :--- | :--- |
| 大模型 key | 诊断页的回放、异常分数曲线与诊断报告的数据部分（文字由模板生成）；质检页的处理、看板与缺陷预警 | 两个页面的对话，“用大模型撰写报告文字” |
| 诊断服务的模型（上面前 4 条命令） | 首页、质检页 | 诊断页的回放（页面给出需要运行的命令） |
| YOLO11n 权重 | 首页、诊断页；质检页显示页面数据库中已有的数据 | 质检页的处理按钮 |
| 工艺文件索引 | 质检页的处理、看板与缺陷预警（不附带关联工艺原因摘要） | 对话中的工艺文件检索 |
| embedding 模型（索引已建立） | 缺陷预警的关联工艺原因摘要（不需要模型） | 对话中的工艺文件检索 |

分组汇报的演示流程、示例问题、预期回答与备用方案见 `docs/demo/汇报演示脚本.md`。

#### 页面

- 首页 `app/Home.py` 显示大模型配置状态。诊断页 `app/pages/1_诊断.py`：选择测试轴承，按步、拖动或自动播放回放快照，查看异常分数曲线与最新诊断报告，并向诊断智能体提问。质检页 `app/pages/2_质检.py`：逐批处理模拟产线（“处理下一批”“处理剩余全部”，YOLO 有 GPU 时用 GPU），查看各机台的缺陷看板、机台趋势与最新缺陷预警（附带工艺文件中的可能工艺原因），并向质检智能体提问（`app/pages/` 下按文件名前缀的数字排序）。
- 诊断报告的数字与类别字段由代码从诊断服务填入；对话回答由代码核对数字与结论，发现没有来源的数字或与诊断服务矛盾的说法时在回答下方提示。换轴承、重置或回放退回到提问时的快照之前，对话清空。
- 诊断页需要诊断服务的模型（上面“诊断服务”的 `fit` 及其前置训练）。没有 key 时回放、曲线和诊断报告的数据部分照常可用，报告文字由模板生成，对话区禁用并给出提示。
- 质检页需要 YOLO11n 权重、共用划分表与工艺文件索引（`python -m idam.neu.rag build`），使用自己的数据库 `results/neu/quality/app.db`（与命令行的 `quality.db` 分开，可在页面上清空）。质检智能体只能读取检测记录，唯一写入数据的工具是“处理下一批图片”；回答经代码核对（数字的来源、是否声称修改了数据、引用的工艺文件是否来自本轮检索）。没有 key 时处理、看板与缺陷预警照常可用，对话区禁用；没有工艺文件索引或 embedding 模型时页面给出提示，其余功能照常。

#### 验收

```powershell
# 诊断智能体验收：按 docs/acceptance/diagnosis_agent.md 用真实大模型提问（约 11 次调用），对话记录写入 results/agents/diagnosis_acceptance.md
python -m idam.agents.diagnosis_acceptance

# 质检智能体验收：按 docs/acceptance/quality_agent.md，用真实大模型、YOLO11n 与 bge-small-zh-v1.5 和自己的临时数据库运行（约 12~20 次调用），
# 对话记录写入 results/agents/quality_acceptance.md（副本 docs/report/transcripts/quality_acceptance.md）
python -m idam.agents.quality_acceptance
```

---

## 一、`docs/` 元数据说明文档

所有元数据均核验自原始官方文献、标注样本与实际文件结构，便于快速查阅参数、对齐基准与规避数据工程陷阱。

### 1. XJTU-SY 滚动轴承数据集文档（`docs/XJTU-SY/`）

| 文档 | 内容摘要 |
| :--- | :--- |
| [docs/XJTU-SY/README.md](docs/XJTU-SY/README.md) | 总览导航、快速参数卡（25.6 kHz / 1 min / 1.28 s / 32,768 点）、目录规范与官方引用格式 |
| [docs/XJTU-SY/01_dataset_metadata.md](docs/XJTU-SY/01_dataset_metadata.md) | 试验台与采集系统、LDK UER204 几何参数、3 种工况及理论故障特征频率（FTF/BPFO/BPFI/BSF）、全部 15 个轴承样本明细表、失效阈值两种口径（$10\times A_h$ 与 $20\text{ g}$）及与 IMS/FEMTO-ST 对比 |
| [docs/XJTU-SY/02_references_summary.md](docs/XJTU-SY/02_references_summary.md) | `Important References` 全部 5 篇文献精读（区分 3 篇直接评测 XJTU-SY 的文献与 2 篇同团队可迁移方法论文献）及公开基准成绩表（IEEE TR 2018 混合预测 CRA、MSSP 2019 DSCN Score/RMSE） |
| [docs/XJTU-SY/03_analysis_and_modeling_guide.md](docs/XJTU-SY/03_analysis_and_modeling_guide.md) | 8 个高频工程避坑点（CSV 整数排序、归一化 RUL 反算、逐帧 z-score 权衡、水平通道载荷敏感性等）、按任务推荐建模路线与 Python 读取/包络谱模板 |

### 2. NEU-CLS & NEU-DET 表面缺陷数据集文档（`docs/NEU/`）

| 文档 | 内容摘要 |
| :--- | :--- |
| [docs/NEU/README.md](docs/NEU/README.md) | 总览导航、NEU-CLS 与 NEU-DET 规格对比速查卡、6 类缺陷中英文及文件前缀对照表与官方引用格式 |
| [docs/NEU/01_dataset_metadata.md](docs/NEU/01_dataset_metadata.md) | 6 类热轧带钢缺陷的视觉特征与易混淆难点、图像格式与通道规范、Pascal VOC XML 标注结构逐字段解析 |
| [docs/NEU/02_analysis_and_modeling_guide.md](docs/NEU/02_analysis_and_modeling_guide.md) | 7 个高频工程避坑点（`Thumbs.db` 过滤、单通道灰度适配、无预设划分、两数据集同源防泄露等）、分类/检测推荐路线与 Python 加载/VOC 转 YOLO 模板 |

---

## 二、`datasets/` 本地实验数据

> 说明：`/datasets/` 已配置在 `.gitignore` 中，不随代码库提交。以下为当前本地 `datasets/` 目录的实测结构与规模（总计约 **876.7 MB**）。

### 1. XJTU-SY 轴承振动数据（`datasets/XJTU-SY/`，约 774.7 MB）

为兼顾本地磁盘与训练效率，当前本地择取了全数据集 3 个工况中最轻量的 **工况 1（`35Hz12kN`：转速 2,100 rpm / 转频 35 Hz，水平径向载荷 12 kN）**，包含该工况下全部 5 个轴承的完整全寿命周期数据（共 **616 个 CSV**，支持单工况 4 训练 / 1 测试或 5 折留一交叉验证）：

| 本地路径 | CSV 数量 | 实际寿命 | 磁盘体积 | 失效部位 |
| :--- | :---: | :---: | :---: | :--- |
| `datasets/XJTU-SY/35Hz12kN/Bearing1_1/` | 123 | 2 h 3 min | 154.6 MB | 外圈（裂损） |
| `datasets/XJTU-SY/35Hz12kN/Bearing1_2/` | 161 | 2 h 41 min | 199.9 MB | 外圈 |
| `datasets/XJTU-SY/35Hz12kN/Bearing1_3/` | 158 | 2 h 38 min | 199.4 MB | 外圈 |
| `datasets/XJTU-SY/35Hz12kN/Bearing1_4/` | 122 | 2 h 2 min | 155.8 MB | 保持架（断裂） |
| `datasets/XJTU-SY/35Hz12kN/Bearing1_5/` | 52 | 52 min | 65.0 MB | 内圈 + 外圈（复合故障） |

- **数据格式**：每个 CSV 含 `32,768` 行 × 2 列（水平通道、竖直通道），采样率 25.6 kHz、间隔 1 min。
- **理论故障特征频率（35 Hz）**：`FTF = 13.49 Hz`、`BPFO = 107.91 Hz`、`BPFI = 172.09 Hz`、`BSF = 72.33 Hz`。
- **注**：云端完整数据另包含工况 2（`37.5Hz11kN`，1,566 个 CSV，约 2.0 GB，含单一内圈故障）与工况 3（`40Hz10kN`，7,034 个 CSV，约 9.0 GB），以及仅作报告配图用的 `Photographs/`；后续如需跨工况迁移实验可按需补充。

### 2. NEU 钢材表面缺陷视觉数据（`datasets/NEU-DET/`，约 102.0 MB）

本地 `datasets/NEU-DET/` 下同时存放了**图像分类（NEU-CLS）**与**目标检测（NEU-DET）**两套完整数据集，均覆盖 6 类缺陷（`crazing` / `inclusion` / `patches` / `pitted_surface` / `rolled-in_scale` / `scratches`），每类 300 张、共 1,800 张 `200 × 200` 单通道灰度图：

| 本地路径 | 任务类型 | 文件构成 | 磁盘体积 | 备注 |
| :--- | :--- | :--- | :---: | :--- |
| `datasets/NEU-DET/NEU-CLS/` | 6 分类 | 1,800 张 `.bmp` + 1 个 `Thumbs.db` | 75.2 MB | 文件名前缀即标签（`Cr/In/Pa/PS/RS/Sc`），无预设划分 |
| `datasets/NEU-DET/NEU-DET/IMAGES/` | 目标检测（图像） | 1,800 张 `.jpg` | 25.5 MB | 与 `ANNOTATIONS/` 中 XML 严格一一对应 |
| `datasets/NEU-DET/NEU-DET/ANNOTATIONS/` | 目标检测（标注） | 1,800 个 `.xml`（Pascal VOC） | 1.3 MB | 单图可含多个边界框，无预设 `train/val` 划分 |

---

## 三、数据使用关键提醒

1. **XJTU-SY 文件排序**：CSV 按 `1.csv ~ N.csv` 命名，代码读取时务必按文件名整数值排序（`key=lambda p: int(p.stem)`），切勿使用默认字典序。
2. **XJTU-SY 通道与划分**：径向载荷沿水平方向施加，单通道特征/包络谱分析优先选水平通道；训练与测试必须按**轴承个体**划分，严禁将同一轴承的相邻时间片打乱造成数据泄露。
3. **NEU-CLS 杂文件过滤**：`datasets/NEU-DET/NEU-CLS/` 内含 Windows 缩略图缓存 `Thumbs.db`，扫描图像时务必限定 `*.bmp`。
4. **NEU 两数据集同源性**：`NEU-CLS` 与 `NEU-DET` 源自同一批 1,800 张图，严禁跨数据集混用训练/测试造成数据泄露。
