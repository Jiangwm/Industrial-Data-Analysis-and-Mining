# XJTU-SY 滚动轴承加速寿命试验数据集元数据说明

本目录基于 Google Drive 中 `XJTU-SY_Bearing_Datasets/Important References` 内的全部 5 篇核心文献与 `ReadMe.txt` 整理而成，旨在为后续的**信号处理、健康指标构建、故障诊断与剩余使用寿命（RUL）预测**提供准确、可直接落地的元数据参考与建模指南。

## 文档导航

| 文档 | 核心内容 | 适用场景 |
| :--- | :--- | :--- |
| [01_dataset_metadata.md](./01_dataset_metadata.md) | 试验平台、LDK UER204 轴承参数、3 种工况、**理论故障特征频率（BPFO/BPFI/BSF/FTF）**、采样与目录规范、**15 个轴承完整样本明细表**、失效阈值口径差异 | 查参数、核对目录与标签、计算频带、做 EDA |
| [02_references_summary.md](./02_references_summary.md) | `Important References` 中全部 5 篇文献的精读、任务定位区分（3 篇直接评测 XJTU-SY + 2 篇同团队可迁移方法论）、实验划分与**官方基准成绩表** | 选基线模型、对标 SOTA 指标、复现论文 |
| [03_analysis_and_modeling_guide.md](./03_analysis_and_modeling_guide.md) | 工程避坑清单、通道与归一化策略、RUL 标签构造与评估窗口、故障诊断/RUL 预测推荐工作流与 Python 读取/频谱分析参考模板 | 写数据加载器、特征工程、训练与评估脚本 |

## 快速元数据卡片（Quick Facts）

- **发布机构**：西安交通大学（雷亚国教授团队）× 浙江长兴昇阳科技有限公司（SY）
- **试验对象**：15 个 **LDK UER204** 滚动轴承（3 种工况 × 每工况 5 个轴承）
- **传感器与采样**：2 个 PCB 352C33 单向加速度传感器（水平 + 竖直，正交 90° 安装）；采样频率 **25.6 kHz**，采样间隔 **1 min**，每次采样时长 **1.28 s**（每个 CSV 含 **32,768** 个采样点 × 2 列）
- **数据规模**：共 **9,216** 个 CSV 文件（工况 1：616 个；工况 2：1,566 个；工况 3：7,034 个），单个 CSV 约 1.3 MB，原始分卷压缩包约 4.4 GB
- **寿命跨度**：42 min（`Bearing2_4`）~ 2,538 min（`Bearing3_1`），相差约 **60.4 倍**
- **失效类型**：覆盖外圈（磨损/裂损）、内圈（磨损）、保持架（断裂）及多部件复合故障
- **目录结构**（解压后）：
  ```text
  XJTU-SY_Bearing_Datasets/
  ├── 35Hz12kN/          # 工况 1 (2100 rpm, 12 kN)
  │   ├── Bearing1_1/    # 1.csv ~ 123.csv
  │   ├── Bearing1_2/    # 1.csv ~ 161.csv
  │   ├── Bearing1_3/    # 1.csv ~ 158.csv
  │   ├── Bearing1_4/    # 1.csv ~ 122.csv
  │   └── Bearing1_5/    # 1.csv ~ 52.csv
  ├── 37.5Hz11kN/        # 工况 2 (2250 rpm, 11 kN)
  │   ├── Bearing2_1/    # 1.csv ~ 491.csv
  │   ├── Bearing2_2/    # 1.csv ~ 161.csv
  │   ├── Bearing2_3/    # 1.csv ~ 533.csv
  │   ├── Bearing2_4/    # 1.csv ~ 42.csv
  │   └── Bearing2_5/    # 1.csv ~ 339.csv
  └── 40Hz10kN/          # 工况 3 (2400 rpm, 10 kN)
      ├── Bearing3_1/    # 1.csv ~ 2538.csv
      ├── Bearing3_2/    # 1.csv ~ 2496.csv
      ├── Bearing3_3/    # 1.csv ~ 371.csv
      ├── Bearing3_4/    # 1.csv ~ 1515.csv
      └── Bearing3_5/    # 1.csv ~ 114.csv
  ```

## 官方引用要求

使用 XJTU-SY 轴承数据集发表论文或技术报告时，官方要求引用以下首发论文：

> WANG Biao, LEI Yaguo, LI Naipeng, LI Ningbo. A hybrid prognostics approach for estimating remaining useful life of rolling element bearings[J]. *IEEE Transactions on Reliability*, 2020, 69(1): 401–412. DOI: `10.1109/TR.2018.2882682`

中文解读文献：

> 雷亚国, 韩天宇, 王彪, 李乃鹏, 闫涛, 杨军. XJTU-SY 滚动轴承加速寿命试验数据集解读[J]. *机械工程学报*, 2019, 55(16): 1–6. DOI: `10.3901/JME.2019.16.001`
