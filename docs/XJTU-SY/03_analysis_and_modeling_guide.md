# 03. XJTU-SY 数据集分析与建模实操指南

本文档提炼自全部参考文档中的工程细节与实验教训，帮助在编写数据加载、探索性分析（EDA）、故障诊断和 RUL 预测代码时避开常见陷阱。

---

## 1. 高频工程避坑清单（Pitfalls & Best Practices）

| 序号 | 常见陷阱 | 原因与后果 | 推荐做法 |
| :---: | :--- | :--- | :--- |
| 1 | **CSV 文件按字符串字典序排序** | `os.listdir()` 会排成 `1.csv, 10.csv, 100.csv, 2.csv...`，彻底打乱时间轴与 RUL 标签 | 必须按文件名整数值排序：`sorted(files, key=lambda p: int(p.stem))` |
| 2 | **直接回归原始 RUL（分钟）** | 15 个轴承寿命跨度达 **60.4 倍**（42 min ~ 2,538 min），直接用 MSE 训练会导致模型被长寿命轴承主导、短寿命严重欠拟合 | 使用归一化 RUL（$[0, 1]$）或分段线性 RUL（Piecewise Linear，设定退化起始点 FPT 之前为恒定值 1） |
| 3 | **归一化 RUL 反算在早期爆炸** | 公式 $\text{PreRUL}_t = \frac{\hat{y}_t}{1-\hat{y}_t} P_t$ 在运行初期 $\hat{y}_t \to 1$ 时分母趋近 0，微小误差会被放大成极大毛刺 | 对 $\hat{y}_t$ 做裁剪（如 `clip(0, 0.99)`），并在**后 50% 寿命**或 **FPT 之后**计算评估指标 |
| 4 | **逐帧 z-score 抹除幅值增长信息** | 对单帧 1.28 s 信号各自减去 $\mu^t$ 除以 $\sigma^t$ 后，RMS 能量随退化增长的趋势被抹掉（仅保留波形冲击性/峭度信息） | 若做传统特征工程/HI 构建，**切勿**逐帧 z-score；若做端到端 CNN（如 DSCN），必须配合多步时间滑窗（如 $S=5$）或在通道中显式保留能量特征 |
| 5 | **忽略水平与竖直通道物理差异** | 径向载荷施加在**水平方向**，水平通道通常比竖直通道更早、更强地反映承载区故障 | 单通道分析/包络谱诊断优先选**水平通道**；深度学习推荐**双通道联合输入**（$L \times 2$），让模型自动加权 |
| 6 | **跨工况直接混合训练导致样本失衡** | 工况 3 占总 CSV 数的 **76.3%**，工况 1 仅占 **6.7%** | 按工况分层采样（Stratified Sampling）、按轴承重加权，或采用同工况内划分（如 DSCN 的 4 训练 / 1 测试） |
| 7 | **数据泄露（Data Leakage）** | 将同一轴承的相邻时间片随机打乱分入训练集和测试集，会导致虚高的测试精度 | 严格按**轴承个体**划分训练集/验证集/测试集（GroupKFold / Leave-One-Bearing-Out） |
| 8 | **仅看 PHM Score 指标** | Score 呈指数增长，单个严重滞后预测点就会主导全局分数 | 始终将 **RMSE / MAE** 与 **PHM Score** 或 **CRA** 联合汇报 |

---

## 2. 按任务类型推荐的分析与建模路线

### 2.1 任务 A：健康监测与退化趋势分析（EDA / HI 构建）
- **时域基础特征**：RMS（有效值）、Peak（峰值/最大幅值 MA）、Peak-to-Peak（峰峰值）、Kurtosis（峭度，对早期点蚀冲击极敏感）、Crest Factor（峰值因子）、Impulse Factor（脉冲因子）。
- **频域与时频域特征**：频域平均幅值、重心频率、小波包频带能量比（官方解读图 6 验证了 RMS、频域平均幅值、小波包频带能量比在 `Bearing3_1` 上均呈现清晰递增退化趋势）。
- **退化起始点（FPT）检测**：
  - 简单工程基线：$3\sigma$ 准则（以各轴承前 10%~20% 平稳运行期计算 HI 的均值 $\mu_0$ 和标准差 $\sigma_0$，连续 $k$ 分钟超过 $\mu_0 + 3\sigma_0$ 判定进入退化期）。
  - 进阶方法：LOESS 平滑 + 变点检测 / 自适应阈值（参考 IEEE TR 2018 论文）。

### 2.2 任务 B：故障部位诊断（外圈 / 内圈 / 保持架 / 复合故障）
- **物理诊断路线**：截取各轴承寿命末段（如最后 10%~20% 的 CSV）水平通道信号 → 希尔伯特变换（Hilbert）求包络谱 → 对照 [01_dataset_metadata.md](./01_dataset_metadata.md) 第 3.2 节中对应工况的 **BPFO / BPFI / BSF / FTF** 及其 2×/3× 倍频、转频边带进行定位。
- **智能分类路线**：从 15 个轴承的早期正常阶段提取“正常”样本，从末期严重退化阶段按失效部位标注提取“外圈/内圈/保持架/复合故障”样本；建议用 **STFT 时频图 / 1D-FFT 频谱** 作为分类器输入（跨工况下建议做**阶次分析**或按转频 $f_r$ 归一化频率轴，以消除 35 / 37.5 / 40 Hz 转速差异）。

### 2.3 任务 C：剩余使用寿命（RUL）预测
- **数据稀缺 / 在线单轴承外推**：沿用 `hybrid_prognostics.pdf` 路线（水平通道 MA + LOESS 平滑 + 指数/双指数退化模型 + 粒子滤波 PF 或 RVM 外推至阈值 $\omega = 20\text{ g}$）。
- **数据驱动 / 端到端深度学习**：
  - 轻量基线：沿用 `dscn_rul.pdf` 路线（2,560 点/步 × $S=5$ 滑窗 × 双通道，1D 深度可分离残差 CNN + SE 注意力，同工况 4 训练 / 1 测试，可直接与文中的 Score/RMSE 基准表对标）。
  - 进阶升级：融合 `rcnn_rul.pdf` 的 **MC Dropout** 输出 95% 置信区间，或引入 `mscan_rul.pdf` 的**多尺度卷积 + 时序注意力**，并结合 **Piecewise Linear RUL**（基于 FPT 截断健康阶段标签）。

---

## 3. Python 快速读取与特征/包络谱参考模板

以下代码可直接作为项目的数据加载与分析起步模块：

```python
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import hilbert

FS = 25600  # 采样频率 25.6 kHz
SAMPLES_PER_FILE = 32768  # 1.28 s

# LDK UER204 几何参数与工况配置
BEARING_GEOM = {"d": 7.92, "D": 34.55, "Z": 8, "alpha_deg": 0.0}
CONDITIONS = {
    "35Hz12kN":   {"rpm": 2100, "fr": 35.0, "load_kn": 12},
    "37.5Hz11kN": {"rpm": 2250, "fr": 37.5, "load_kn": 11},
    "40Hz10kN":   {"rpm": 2400, "fr": 40.0, "load_kn": 10},
}

def calc_fault_freqs(fr: float) -> dict:
    """计算指定转频 fr (Hz) 下 LDK UER204 的理论故障特征频率。"""
    d, D, Z = BEARING_GEOM["d"], BEARING_GEOM["D"], BEARING_GEOM["Z"]
    cos_a = np.cos(np.deg2rad(BEARING_GEOM["alpha_deg"]))
    ratio = (d / D) * cos_a
    return {
        "fr": fr,
        "FTF":  0.5 * fr * (1 - ratio),
        "BPFO": 0.5 * Z * fr * (1 - ratio),
        "BPFI": 0.5 * Z * fr * (1 + ratio),
        "BSF":  (D / (2 * d)) * fr * (1 - ratio ** 2),
    }

def list_bearing_csvs(bearing_dir: str | Path) -> list[Path]:
    """按时间顺序（文件名整数）列出单个轴承目录下的所有 CSV 文件。"""
    files = list(Path(bearing_dir).glob("*.csv"))
    return sorted(files, key=lambda p: int(p.stem))

def load_snapshot(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """读取单个 1.28 s 快照，返回 (水平信号, 竖直信号)。"""
    df = pd.read_csv(csv_path)
    return df.iloc[:, 0].to_numpy(dtype=np.float32), df.iloc[:, 1].to_numpy(dtype=np.float32)

def extract_time_features(sig: np.ndarray) -> dict:
    """提取单个快照的常用时域退化指标。"""
    rms = float(np.sqrt(np.mean(sig ** 2)))
    peak = float(np.max(np.abs(sig)))
    std = float(np.std(sig)) + 1e-12
    kurtosis = float(np.mean(((sig - np.mean(sig)) / std) ** 4))
    return {
        "rms": rms,
        "max_abs": peak,          # IEEE TR 2018 使用的 MA 指标
        "kurtosis": kurtosis,
        "crest_factor": peak / (rms + 1e-12),
    }

def compute_envelope_spectrum(sig: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """计算希尔伯特包络谱（用于定位 BPFO/BPFI/BSF/FTF）。"""
    env = np.abs(hilbert(sig - np.mean(sig)))
    env = env - np.mean(env)
    n = len(env)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amp = (2.0 / n) * np.abs(np.fft.rfft(env))
    return freqs, amp
```
