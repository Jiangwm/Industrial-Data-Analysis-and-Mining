# 01. NEU-CLS & NEU-DET 完整数据集元数据手册

本文档基于 Google Drive 实测核验的文件结构与样本标注，详细说明 `NEU-CLS` 与 `NEU-DET` 的物理背景、6 类缺陷视觉特性、图像格式规范以及 Pascal VOC XML 标注结构。

---

## 1. 数据集背景与核心视觉挑战

NEU 热轧带钢表面缺陷数据库由东北大学（NEU）采集发布，是工业视觉质检领域最经典的基准数据集之一。尽管总样本量仅 1,800 张、分辨率为 `200 × 200`，但它集中体现了真实工业产线视觉检测的三大核心难点：

1. **类内差异极大（High Intra-class Variance）**：同一缺陷在形态、方向、尺度上差异显著（例如 `scratches` 划痕可能呈水平、竖直或斜向，且粗细长短不一）。
2. **类间相似性高（High Inter-class Similarity）**：不同缺陷外观高度混淆，例如 `rolled-in_scale`（压入氧化铁皮）、`crazing`（龟裂）与 `pitted_surface`（麻点）在低对比度下纹理极为接近。
3. **光照与材质变化显著**：受热轧钢板表面氧化层与工业光源波动影响，同类别图像的背景灰度均值和对比度变化剧烈。

---

## 2. 6 类表面缺陷物理特征与识别难度分析

| 类别 ID | 英文名 (`NEU-DET`) | 缩写 (`NEU-CLS`) | 中文名 | 典型视觉形态 | 常见混淆类别 / 检测难点 |
| :---: | :--- | :---: | :--- | :--- | :--- |
| 0 | `crazing` | `Cr` | 龟裂 | 细密网状或树枝状微小裂纹，常覆盖较大区域 | 对比度低、边界模糊，是 **NEU-DET 中 AP 最低、最难定位的类别**，易与 `rolled-in_scale` 混淆 |
| 1 | `inclusion` | `In` | 夹杂 | 呈点状、条状或块状的深色非金属夹杂物，多沿轧制方向分布 | 细长夹杂易与 `scratches` 混淆，点状夹杂易与 `pitted_surface` 混淆 |
| 2 | `patches` | `Pa` | 斑块 | 面积较大、边缘不规则的高对比度深色/浅色块状区域 | 特征最显著，分类与检测精度通常最高 |
| 3 | `pitted_surface` | `PS` | 麻点 / 点蚀表面 | 局部或成片分布的细小凹坑/麻点纹理 | 密集细小目标，框选边界较主观，易与 `rolled-in_scale` 混淆 |
| 4 | `rolled-in_scale` | `RS` | 压入氧化铁皮 | 鱼鳞状、带状或点片状压入氧化皮，灰度层次杂乱 | 与 `crazing` 和 `pitted_surface` 高度相似，检测 AP 偏低 |
| 5 | `scratches` | `Sc` | 划痕 | 细长、方向性强的亮色或暗色条纹（长宽比极端） | 极端长宽比（极细长框），对 Anchor 比例或无锚框检测器（Anchor-Free）较敏感 |

---

## 3. `NEU-CLS` 与 `NEU-DET` 详细规格对比

| 属性 | `NEU-CLS` | `NEU-DET` |
| :--- | :--- | :--- |
| 核心用途 | 图像分类、纹理特征提取（LBP/GLCM/HOG）、小样本/迁移学习 | 目标检测（Faster R-CNN / YOLO / RT-DETR）、缺陷定位与计数 |
| 图像总数 | 1,800（6 类 × 300） | 1,800（6 类 × 300） |
| 文件格式 | `.bmp`（无压缩 8-bit 灰度图） | `.jpg`（有损压缩灰度图） |
| 分辨率与通道 | `200 × 200`，单通道灰度（`depth = 1`） | `200 × 200`，单通道灰度（`depth = 1`） |
| 文件命名规则 | `<缩写>_<1~300>.bmp`（如 `Cr_1.bmp`, `PS_1.bmp`） | `<全称>_<1~300>.jpg`（如 `crazing_1.jpg`, `rolled-in_scale_1.jpg`） |
| 标注方式 | 文件名前缀即为类别标签（单图单标签） | 同名 `.xml` 文件（Pascal VOC 格式，**单图可含 1 个或多个目标框**） |
| 额外非数据文件 | 含 1 个 `Thumbs.db`（4.9 MB，需过滤） | 无额外杂文件（`IMAGES/` 与 `ANNOTATIONS/` 严格一一对应各 1,800 个） |
| 预设划分 | 无（需自行按类分层划分） | 无（与 Kaggle 常见的 `train/validation` 预划分版不同，此为官方扁平原版） |

---

## 4. `NEU-DET` Pascal VOC XML 标注结构解析

实测抽检 `ANNOTATIONS/crazing_100.xml` 的完整内容如下（展示典型的单图多目标标注）：

```xml
<annotation>
	<folder>cr</folder>
	<filename>crazing_100.jpg</filename>
	<source>
		<database>NEU-DET</database>
	</source>
	<size>
		<width>200</width>
		<height>200</height>
		<depth>1</depth>
	</size>
	<segmented>0</segmented>
	<object>
		<name>crazing</name>
		<pose>Unspecified</pose>
		<truncated>1</truncated>
		<difficult>0</difficult>
		<bndbox>
			<xmin>1</xmin>
			<ymin>10</ymin>
			<xmax>108</xmax>
			<ymax>121</ymax>
		</bndbox>
	</object>
	<!-- 同一张图可包含多个 <object> 节点 -->
</annotation>
```

### 关键字段说明与注意事项

- **`<folder>`**：记录的是标注时的原始简称（如 `cr`），**并非**实际图片目录名 `IMAGES`，解析脚本不应依赖 `<folder>` 拼接路径。
- **`<filename>`**：对应 `IMAGES/` 下的文件名（如 `crazing_100.jpg`）。注意：部分版本或极少数 XML 中 `<filename>` 可能缺少 `.jpg` 后缀，最稳妥的做法是直接以 **XML 文件名主干（`xml_path.stem + ".jpg"`）** 关联图片。
- **`<size>`**：`width = 200`, `height = 200`, `depth = 1`（单通道灰度）。
- **`<object>`**：
  - 一张图像通常包含 **1 ~ 5+ 个**目标框（全数据集 1,800 张图总计约 **4,189 个**标注框）。
  - 极少数图像中可能同时出现与文件名主类别不同的第二类缺陷框（因为同一块钢板上可能并发两种缺陷），解析时务必以每个 `<object><name>` 为准，不要用文件名覆盖框类别。
- **`<bndbox>`**：采用 Pascal VOC 标准 **1-indexed 像素坐标**（`xmin, ymin >= 1`，`xmax, ymax <= 200`）。转换为 YOLO 归一化坐标 `[x_center, y_center, w, h]` 时需注意边界裁剪到 `[0, 1]`。
