# NEU-CLS & NEU-DET 钢材表面缺陷数据集元数据说明

本目录基于 Google Drive 中实际解压的 `NEU-CLS` 与 `NEU-DET` 原始文件结构、XML 标注样本及东北大学（Northeastern University, NEU）官方规范整理，用于指导**工业表面缺陷图像分类（NEU-CLS）**与**目标检测定位（NEU-DET）**的数据探索与建模实验。

## 文档导航

| 文档 | 核心内容 | 适用场景 |
| :--- | :--- | :--- |
| [01_dataset_metadata.md](./01_dataset_metadata.md) | 采集背景、6 类缺陷外观特征与视觉难点、`NEU-CLS` 与 `NEU-DET` 详细规格对比、Pascal VOC XML 标注字段逐项解析 | 核对标签映射、理解图像与标注格式、撰写数据介绍 |
| [02_analysis_and_modeling_guide.md](./02_analysis_and_modeling_guide.md) | 工程避坑清单（含 `Thumbs.db`、单通道灰度、无预设划分、VOC 坐标转换等）、分类/检测推荐路线与评估指标、Python 加载与 VOC→YOLO 转换模板 | 写数据加载器、数据集划分、格式转换与训练脚本 |

## 快速元数据卡片（Quick Facts）

- **发布机构**：东北大学（Northeastern University, NEU）宋克臣教授团队
- **检测对象**：热轧带钢（Hot-rolled steel strip）表面 6 种典型缺陷
- **共享基础**：两个数据集源自**同一批 1,800 张 200 × 200 灰度图像**（每类 300 张，类别完全均衡），分别服务于**图像级分类（CLS）**与**框级目标检测（DET）**
- **云端实际目录结构与体积**（已实测核验）：

| 维度 | `NEU-CLS`（表面缺陷分类） | `NEU-DET`（表面缺陷检测） |
| :--- | :--- | :--- |
| 任务类型 | 6 分类（图像级标签，隐含在文件名前缀中） | 6 类目标检测（Pascal VOC `.xml` 边界框标注） |
| 图像数量 | **1,800 张**（另含 1 个 Windows 遗留 `Thumbs.db`） | **1,800 张**（配 1,800 个同名 `.xml` 标注） |
| 图像格式与尺寸 | `.bmp` 无损 8-bit 灰度图，`200 × 200 × 1`（每张固定 41,078 B） | `.jpg` 有损灰度图，`200 × 200 × 1`（每张约 7 ~ 23 KB） |
| 解压后体积 | 约 **78.8 MB**（原压缩包 `NEU-CLS.rar` 50.7 MB） | 约 **30 MB**（原压缩包 `NEU-DET.zip` 27.6 MB） |
| 目录布局 | 扁平单目录（所有 `.bmp` 直接在 `NEU-CLS/` 下） | 官方扁平布局（`IMAGES/` + `ANNOTATIONS/`，**无预设 train/val 划分**） |

```text
├── NEU-CLS/
│   ├── Cr_1.bmp ~ Cr_300.bmp          # 龟裂 (300)
│   ├── In_1.bmp ~ In_300.bmp          # 夹杂 (300)
│   ├── Pa_1.bmp ~ Pa_300.bmp          # 斑块 (300)
│   ├── PS_1.bmp ~ PS_300.bmp          # 麻点 (300)
│   ├── RS_1.bmp ~ RS_300.bmp          # 压入氧化铁皮 (300)
│   ├── Sc_1.bmp ~ Sc_300.bmp          # 划痕 (300)
│   └── Thumbs.db                      # ⚠ Windows 缩略图缓存 (4.9 MB)，读取时必须过滤！
└── NEU-DET/
    ├── IMAGES/                        # 1,800 张 .jpg 图像 (如 crazing_1.jpg)
    └── ANNOTATIONS/                   # 1,800 个 .xml 标注 (如 crazing_1.xml)
```

## 6 类缺陷命名对照表

| 类别 ID | 中文缺陷名 | `NEU-CLS` 文件前缀 | `NEU-DET` 文件前缀 & XML `<name>` | 图像数 |
| :---: | :--- | :---: | :---: | :---: |
| 0 | 龟裂 / 裂纹 | `Cr_` | `crazing` | 300 |
| 1 | 夹杂 | `In_` | `inclusion` | 300 |
| 2 | 斑块 | `Pa_` | `patches` | 300 |
| 3 | 麻点 / 点蚀表面 | `PS_` | `pitted_surface` | 300 |
| 4 | 压入氧化铁皮 | `RS_` | `rolled-in_scale` | 300 |
| 5 | 划痕 | `Sc_` | `scratches` | 300 |

## 官方引用格式

- **NEU-CLS（分类数据集）**：
  > K. Song, Y. Yan. A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects[J]. *Applied Surface Science*, 2013, 285: 858–864.
- **NEU-DET（检测数据集）**：
  > Y. He, K. Song, Q. Meng, Y. Yan. An end-to-end steel surface defect detection approach via fusing multiple hierarchical features[J]. *IEEE Transactions on Instrumentation and Measurement*, 2020, 69(4): 1493–1504.
