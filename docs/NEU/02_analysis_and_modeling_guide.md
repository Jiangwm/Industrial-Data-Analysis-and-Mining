# 02. NEU-CLS & NEU-DET 分析与建模实操指南

本文档针对云端已解压的 `NEU-CLS` 与 `NEU-DET` 实际目录结构，总结高频工程避坑点、推荐实验路线，并提供可直接运行的 Python 数据加载与格式转换代码。

---

## 1. 高频工程避坑清单（Pitfalls & Best Practices）

| 序号 | 常见陷阱 | 原因与后果 | 推荐做法 |
| :---: | :--- | :--- | :--- |
| 1 | **`NEU-CLS/` 里的 `Thumbs.db` 导致读取报错** | 实测 `NEU-CLS/` 下共 1,801 个文件，含 1 个 4.9 MB 的 Windows 缓存 `Thumbs.db` | 遍历时强制按扩展名过滤：`Path(dir).glob("*.bmp")` |
| 2 | **把官方扁平版当成 Kaggle `train/val` 版** | 当前云端 `NEU-DET` 是官方原版（`IMAGES/` + `ANNOTATIONS/`），没有预设训练/验证集 | 固定随机种子（如 `seed=42`），使用 `StratifiedShuffleSplit` 按 6 类主标签做 **8:2** 或 **7:1.5:1.5** 分层划分 |
| 3 | **单通道灰度图直接输入 3 通道预训练模型** | 原始图像均为单通道（`200 × 200 × 1`），ResNet/YOLO/ViT 预训练权重默认期望 3 通道 RGB | 用 `Image.open(p).convert("RGB")` 或 `cv2.imread(p, cv2.IMREAD_COLOR)` 复制为 3 通道（或修改首层卷积为 `in_channels=1`） |
| 4 | **忽略 `NEU-DET` 与 `NEU-CLS` 的图像同源性** | 两个数据集本质上是同一批 1,800 张图（仅格式为 `.jpg` vs `.bmp`） | **切勿**用 `NEU-CLS` 训练分类器再去 `NEU-DET` 上测分类，或混在一起扩充数据，否则会造成严重的**数据泄露** |
| 5 | **用文件名解析 `NEU-DET` 框类别或用 `<folder>` 拼路径** | XML 中 `<folder>` 为 `cr` 而非 `IMAGES`，且个别图像包含跨类并发缺陷框 | 始终以 `IMAGES / (xml_path.stem + ".jpg")` 找图，以每个 `<object><name>` 读取真实框类别 |
| 6 | **过度几何增强破坏物理特征** | 强缩放/强色彩抖动无意义（原图是灰度图），强裁剪容易把 `scratches` 等细长缺陷裁断 | 推荐：**水平/竖直随机翻转、90° 旋转、轻微亮度/对比度扰动（模拟工业光照波动）**；检测任务可开启 Mosaic（最后 10 epoch 关闭） |
| 7 | **小分辨率直接大幅下采样丢失微弱缺陷** | 原图仅 `200 × 200`，若检测模型缩太小会导致 `crazing` 和 `pitted_surface` 细节消失 | 分类可直接用 `224 × 224`；YOLO/Faster R-CNN 检测建议输入尺寸设为 `320 × 320` 或 `416 × 416`（或 `640 × 640`）保留微小缺陷分辨率 |

---

## 2. 推荐分析与建模路线

### 2.1 `NEU-CLS`（表面缺陷图像分类）
- **传统机器学习基线（适合做可解释性对比实验）**：
  - 特征提取：**GLCM（灰度共生矩阵）+ LBP（局部二值模式，原论文基线）+ HOG + 灰度直方图统计量** → **SVM / Random Forest / XGBoost**。
  - 预期准确率：传统手工特征 + SVM 通常可达 **95% ~ 98%**。
- **深度学习基线**：
  - 轻量级 CNN：**ResNet-18 / MobileNetV3 / ConvNeXt-Tiny / EfficientNet-B0**（ImageNet 预训练微调）。
  - 预期准确率：在 8:2 分层划分下，微调 ResNet-18 通常可达 **98.5% ~ 99.5%+**。
- **评估指标**：Accuracy、Macro-F1、**6×6 混淆矩阵（Confusion Matrix）**（重点观察 `crazing` vs `rolled-in_scale` 的误判情况）。

### 2.2 `NEU-DET`（表面缺陷目标检测）
- **推荐模型**：
  - 单阶段实时检测：**YOLOv8n / YOLOv8s / YOLO11n**（Ultralytics 框架，转换 YOLO 标签后几行代码即可训练，速度快、mAP 高）。
  - 两阶段经典对比：**Faster R-CNN (ResNet50-FPN)**（经典工业检测基线，对小目标召回稳健）。
- **评估指标**：
  - **mAP@0.5**（主要指标，NEU-DET 论文常见区间为 **72% ~ 80%+**）
  - **mAP@0.5:0.95**（严格定位指标）
  - **Per-class AP@0.5**（重点分析 `crazing` 与 `rolled-in_scale` 的低 AP 瓶颈与改进收益）
  - **FPS / 参数量**（衡量工业在线质检的实时部署能力）

---

## 3. Python 实用模板代码

### 3.1 读取 `NEU-CLS` 并生成分层划分表

```python
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

CLS_MAP = {
    "Cr": "crazing",
    "In": "inclusion",
    "Pa": "patches",
    "PS": "pitted_surface",
    "RS": "rolled-in_scale",
    "Sc": "scratches",
}
CLASS_NAMES = list(CLS_MAP.values())

def load_neu_cls_dataframe(neu_cls_dir: str | Path) -> pd.DataFrame:
    """安全扫描 NEU-CLS 目录（自动忽略 Thumbs.db），返回图像路径与标签表。"""
    rows = []
    for img_path in sorted(Path(neu_cls_dir).glob("*.bmp")):
        prefix = img_path.stem.split("_")[0]
        label_name = CLS_MAP[prefix]
        rows.append({
            "path": str(img_path),
            "prefix": prefix,
            "label_name": label_name,
            "label_id": CLASS_NAMES.index(label_name),
        })
    return pd.DataFrame(rows)

# 示例：8:2 分层划分训练集与验证集
# df = load_neu_cls_dataframe("/content/drive/MyDrive/.../NEU-CLS")
# train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["label_id"], random_state=42)
```

### 3.2 将 `NEU-DET`（Pascal VOC XML）一键转换为 YOLO 格式

```python
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split

DET_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

def convert_neu_det_to_yolo(
    neu_det_dir: str | Path,
    out_dir: str | Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> None:
    """将扁平的 NEU-DET (IMAGES + ANNOTATIONS) 转为标准 YOLO 目录与 data.yaml。"""
    neu_det_dir = Path(neu_det_dir)
    out_dir = Path(out_dir)
    img_dir = neu_det_dir / "IMAGES"
    ann_dir = neu_det_dir / "ANNOTATIONS"

    xml_files = sorted(ann_dir.glob("*.xml"))
    # 按文件名主类别做分层划分（例如 rolled-in_scale_1 -> rolled-in_scale）
    stratify_labels = ["_".join(p.stem.split("_")[:-1]) for p in xml_files]
    train_xmls, val_xmls = train_test_split(
        xml_files, test_size=val_ratio, stratify=stratify_labels, random_state=seed
    )

    for split, split_xmls in [("train", train_xmls), ("val", val_xmls)]:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        for xml_path in split_xmls:
            img_path = img_dir / f"{xml_path.stem}.jpg"
            if not img_path.exists():
                continue
            shutil.copy2(img_path, out_dir / "images" / split / img_path.name)

            root = ET.parse(xml_path).getroot()
            size = root.find("size")
            w = float(size.find("width").text)
            h = float(size.find("height").text)

            lines = []
            for obj in root.findall("object"):
                cls_name = obj.find("name").text.strip()
                if cls_name not in DET_CLASSES:
                    continue
                cls_id = DET_CLASSES.index(cls_name)
                box = obj.find("bndbox")
                xmin = max(0.0, float(box.find("xmin").text))
                ymin = max(0.0, float(box.find("ymin").text))
                xmax = min(w, float(box.find("xmax").text))
                ymax = min(h, float(box.find("ymax").text))

                xc = ((xmin + xmax) / 2.0) / w
                yc = ((ymin + ymax) / 2.0) / h
                bw = (xmax - xmin) / w
                bh = (ymax - ymin) / h
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            (out_dir / "labels" / split / f"{xml_path.stem}.txt").write_text(
                "\n".join(lines), encoding="utf-8"
            )

    yaml_text = (
        f"path: {out_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(DET_CLASSES))
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"YOLO 数据集转换完成：{out_dir} (train={len(train_xmls)}, val={len(val_xmls)})")
```
