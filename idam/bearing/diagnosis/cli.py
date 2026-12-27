"""诊断服务命令行：拟合异常检测模型，按时间顺序回放测试轴承。

用法（在项目根目录）：
    conda run -n agents python -m idam.bearing.diagnosis fit
    conda run -n agents python -m idam.bearing.diagnosis replay Bearing1_3 --every 5
    conda run -n agents python -m idam.bearing.diagnosis replay        # 回放划分方案的全部测试轴承

fit：用训练轴承前 10% 寿命进度的快照（特征按各自健康基线归一化）拟合 Isolation Forest，设置读自 [diagnosis.anomaly]。
训练轴承也是测试轴承时（同轴承按时间划分）按轴承留一，每个轴承一折，命名同剩余寿命模型。
replay：用 DiagnosisService 依次诊断第 1 ~ N 个快照，每 --every 步及触发或复位、风险等级变化时打印一行。
输出到 <results_dir>/diagnosis/<split>/：
    anomaly_detector/model_<轴承>.joblib 或 model.joblib   AnomalyDetector，诊断时用 detector_path 取没见过该轴承的那一折
    anomaly_detector.json        各折的训练轴承、训练快照数、阈值与训练分数范围
    replay_<轴承>.csv            每个快照一行：诊断报告的标量字段、命中的故障特征频率（possible_harmonics 列出可能只是
                                 FTF 倍频的命中）、各故障特征频率基频处的峰值倍数、关键特征相对健康基线的变化，
                                 以及真实失效部位与剩余寿命（只用于评估，不进入诊断报告）
    summary.csv                  目录中全部回放的汇总：触发点与触发、复位次数，触发时的失效部位与剩余寿命对比真实值、风险等级变化
    anomaly_scores.png           各轴承异常分数随时间变化，标出阈值、异常起始与触发点、风险等级
"""

import argparse
from collections.abc import Callable
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from idam.bearing.dataset import build_snapshot_table
from idam.bearing.diagnosis.anomaly import AnomalyDetector, trigger_starts
from idam.bearing.diagnosis.service import (
    DEFAULT_CONFIG,
    DETECTOR_DIRNAME,
    RISK_LEVEL_ZH,
    DiagnosisReport,
    DiagnosisService,
    diagnosis_dir,
)
from idam.bearing.folds import remove_stale_models
from idam.bearing.metadata import FAILURE_LOCATION_ZH, get_bearing
from idam.bearing.preprocessing import HEALTH_PROGRESS, compute_health_baselines
from idam.bearing.splits import SPLIT_SCHEMES, SplitScheme, get_split_scheme
from idam.bearing.train_rul import EVALUATION_ZH, plan_folds
from idam.config import load_config, project_path
from idam.plotting import use_chinese_font

FULL_LIFE = (0.0, 1.0)
REFERENCE_FEATURE = "h_rms"  # 退化起始参考：水平通道 RMS（径向载荷沿水平方向施加）
RISK_COLORS = {"medium": "tab:orange", "high": "tab:red"}


# ---------- fit ----------


def fit_detectors(config: dict, scheme: SplitScheme) -> dict:
    """拟合并保存各折的异常检测模型，返回写入 anomaly_detector.json 的内容。"""
    data_root, results_dir = project_path(config["data_root"]), project_path(config["results_dir"])
    params = config.get("diagnosis", {}).get("anomaly", {})
    bearings = list(dict.fromkeys(scheme.train_bearings + scheme.test_bearings))
    health = build_snapshot_table(data_root, bearings, HEALTH_PROGRESS)
    baselines = compute_health_baselines(data_root, bearings)
    # 训练窗口（前 10%）与回放窗口（全寿命）重叠，训练轴承也是测试轴承时按轴承留一
    folds = plan_folds(scheme, HEALTH_PROGRESS, FULL_LIFE)
    out_dir = diagnosis_dir(results_dir, scheme.name)
    model_dir = out_dir / DETECTOR_DIRNAME
    records = []
    for fold in folds:
        detector = AnomalyDetector(**params).fit(fold.train_rows(health), baselines)
        detector.save(model_dir / fold.model_file)
        records.append({"model_file": fold.model_file, "held_out": fold.held_out, **detector.summary()})
    remove_stale_models(model_dir, keep={fold.model_file for fold in folds})
    summary = {
        "split": scheme.name,
        "evaluation": "leave_one_bearing_out" if any(f.held_out for f in folds) else "single_model",
        "health_progress": list(HEALTH_PROGRESS),
        "folds": records,
    }
    (out_dir / "anomaly_detector.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ---------- replay ----------


def format_report(report: DiagnosisReport) -> str:
    """一行文字描述，用于回放时打印。"""
    parts = [
        f"{report.bearing_id} 第 {report.snapshot_index:>3} 个快照（{report.life_progress:6.1%}）",
        f"异常分数 {report.anomaly_score:.3f} / 阈值 {report.anomaly_threshold:.3f}{' 异常' if report.is_anomalous else ' 正常'}，"
        f"连续 {report.consecutive_anomalies}",
    ]
    if report.triggered:
        parts.append(f"已触发（起始第 {report.anomaly_start_index} 个，持续 {report.anomaly_duration_min} min）")
        parts.append(f"{FAILURE_LOCATION_ZH[report.failure_location]}（置信度 {report.failure_location_confidence:.2f}）")
        parts.append(f"剩余寿命 {report.rul_pred_min:.1f} min [{report.rul_lower_min:.1f}, {report.rul_upper_min:.1f}]")
    else:
        parts.append("未触发")
    parts.append(f"风险 {RISK_LEVEL_ZH[report.risk_level]}")
    if report.matched_fault_frequencies:
        parts.append("命中 " + "、".join(
            f"{name} {m.measured_hz:.2f} Hz（{m.peak_ratio:.1f} 倍）" for name, m in report.matched_fault_frequencies.items()
        ))
    return " | ".join(parts)


def replay_row(report: DiagnosisReport, service: DiagnosisService) -> dict:
    """回放 CSV 的一行：诊断报告的标量字段 + 命中频率 + 基频峰值倍数 + 关键特征变化 + 真实值。"""
    row = {k: v for k, v in report.to_dict().items() if not isinstance(v, dict)}
    row["matched_fault_frequencies"] = ";".join(report.matched_fault_frequencies)
    row["possible_harmonics"] = ";".join(
        f"{name}={m.harmonic_order}×{m.possibly_harmonic_of}"
        for name, m in report.matched_fault_frequencies.items() if m.possibly_harmonic_of
    )
    evidence = service.evidence(report.bearing_id, report.snapshot_index)
    for peak in evidence.fault_frequency_peaks:
        if peak.order == 1:
            row[f"peak_ratio_{peak.name}"] = peak.peak_ratio
    for feature, change in report.key_feature_changes.items():
        row[f"change_{feature}"] = change
    bearing = get_bearing(report.bearing_id)
    row["true_failure_location"] = bearing.failure_location
    row["true_rul_min"] = bearing.lifetime_min - report.snapshot_index
    return row


def replay_bearing(service: DiagnosisService, bearing_id: str, every: int = 1, echo: Callable[[str], None] = print) -> pd.DataFrame:
    """按时间顺序诊断 bearing_id 的全部快照，返回每个快照一行的回放表。

    第 1 个、每 every 个、最后一个快照，以及触发或复位、风险等级变化的快照打印一行。
    """
    if every < 1:
        raise ValueError(f"--every 应为正整数，实际为 {every}")
    lifetime = get_bearing(bearing_id).lifetime_min
    rows, previous = [], None
    for k in range(1, lifetime + 1):
        report = service.diagnose(bearing_id, k)
        changed = previous is not None and (report.triggered != previous.triggered or report.risk_level != previous.risk_level)
        if k == 1 or k % every == 0 or k == lifetime or changed:
            echo(format_report(report))
        rows.append(replay_row(report, service))
        previous = report
    return pd.DataFrame(rows)


def _first_snapshot_index(rows: pd.DataFrame) -> int | None:
    """rows（按快照序号排列）中第一行的快照序号；rows 为空时为 None。"""
    return int(rows["snapshot_index"].iloc[0]) if len(rows) else None


def _onset(flags: pd.Series, n_consecutive: int) -> int | None:
    """flags（按快照序号排列，从第 1 个快照起）第一次连续 n_consecutive 个为 True 的起始快照序号。"""
    start = next((s for s in trigger_starts(flags.to_numpy(), n_consecutive) if s is not None), None)
    return None if start is None else start + 1


def summarize_replay(replay: pd.DataFrame, n_consecutive: int = 3) -> dict:
    """一个轴承回放结果的汇总，字段见 summary.csv。

    触发点、异常起始与“触发时”的各项取第一次触发；复位后可能再次触发，n_triggers、n_resets 为触发、复位次数，
    last_trigger_index 为最后一次触发的快照。“after_trigger”的统计取全部处于触发状态的快照。

    退化起始的两个参考（与异常检测无关，只用水平通道 RMS 相对健康基线的倍数）：
    - rms_3sigma_onset：3σ 准则（docs/XJTU-SY/03_analysis_and_modeling_guide.md 2.1 节），前 10% 快照的均值 + 3 倍标准差，
      连续 n_consecutive 个快照超过；
    - rms_double_onset：连续 n_consecutive 个快照的 RMS 达到健康基线的 2 倍。
    """
    replay = replay.sort_values("snapshot_index")
    bearing = get_bearing(replay["bearing_id"].iloc[0])
    truth = bearing.failure_location
    out = {"bearing_id": bearing.bearing_id, "lifetime_min": bearing.lifetime_min, "true_failure_location": truth}

    is_triggered = replay["triggered"].astype(bool)
    was_triggered = is_triggered.shift(fill_value=False)
    triggers = replay[is_triggered & ~was_triggered]
    triggered = replay[is_triggered]
    trigger = triggers.iloc[0] if len(triggers) else None
    start = None if trigger is None else int(trigger["anomaly_start_index"])
    out |= {
        "anomaly_threshold": float(replay["anomaly_threshold"].iloc[0]),
        "n_anomalous_before_start": int(replay.loc[replay["snapshot_index"] < (start or bearing.lifetime_min + 1), "is_anomalous"].sum()),
        "anomaly_start_index": start,
        "anomaly_start_progress": None if start is None else start / bearing.lifetime_min,
        "trigger_index": None if trigger is None else int(trigger["snapshot_index"]),
        "trigger_progress": None if trigger is None else float(trigger["life_progress"]),
        "n_triggers": len(triggers),
        "n_resets": int((~is_triggered & was_triggered).sum()),
        "last_trigger_index": None if trigger is None else int(triggers["snapshot_index"].iloc[-1]),
    }

    change = f"change_{REFERENCE_FEATURE}"
    if change in replay:
        health = replay.loc[replay["life_progress"] <= HEALTH_PROGRESS[1], change]
        onset_3sigma = _onset(replay[change] > health.mean() + 3 * health.std(), n_consecutive)
        onset_double = _onset(replay[change] >= 2.0, n_consecutive)
        for name, onset in (("rms_3sigma_onset", onset_3sigma), ("rms_double_onset", onset_double)):
            out[f"{name}_index"] = onset
            out[f"{name}_progress"] = None if onset is None else onset / bearing.lifetime_min

    if trigger is not None:
        out |= {
            "pred_location_at_trigger": trigger["failure_location"],
            "confidence_at_trigger": float(trigger["failure_location_confidence"]),
            "location_correct_at_trigger": bool(trigger["failure_location"] == truth),
            "location_accuracy_after_trigger": float((triggered["failure_location"] == truth).mean()),
            "rul_pred_at_trigger": float(trigger["rul_pred_min"]),
            "rul_lower_at_trigger": float(trigger["rul_lower_min"]),
            "rul_upper_at_trigger": float(trigger["rul_upper_min"]),
            "true_rul_at_trigger": int(trigger["true_rul_min"]),
            "rul_error_at_trigger": float(trigger["rul_pred_min"] - trigger["true_rul_min"]),
            "rul_in_interval_at_trigger": bool(trigger["rul_lower_min"] <= trigger["true_rul_min"] <= trigger["rul_upper_min"]),
            "rul_mae_after_trigger": float((triggered["rul_pred_min"] - triggered["true_rul_min"]).abs().mean()),
            "rul_coverage_after_trigger": float(
                ((triggered["rul_lower_min"] <= triggered["true_rul_min"]) & (triggered["true_rul_min"] <= triggered["rul_upper_min"])).mean()
            ),
            "matched_at_trigger": trigger["matched_fault_frequencies"] if isinstance(trigger["matched_fault_frequencies"], str) else "",
        }
    for level in ("medium", "high"):
        index = _first_snapshot_index(replay[replay["risk_level"] == level])
        out[f"first_{level}_index"] = index
        out[f"first_{level}_progress"] = None if index is None else index / bearing.lifetime_min
    first_high = out["first_high_index"]
    out["true_rul_at_first_high"] = None if first_high is None else bearing.lifetime_min - first_high
    levels = replay["risk_level"].to_numpy()
    out["risk_level_changes"] = int((levels[1:] != levels[:-1]).sum())
    out["n_high"] = int((levels == "high").sum())
    return out


def plot_anomaly_scores(replays: dict[str, pd.DataFrame], title: str) -> Figure:
    """每个轴承一个子图：异常分数（左轴）、水平 RMS 相对健康基线的倍数（右轴，对数）、阈值、异常起始与触发点，
    背景色为风险等级（橙色为中、红色为高）。"""
    use_chinese_font()
    ncols = min(3, len(replays))
    nrows = int(np.ceil(len(replays) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 3.9 * nrows), squeeze=False)
    change = f"change_{REFERENCE_FEATURE}"
    for ax, (bearing_id, replay) in zip(axes.flat, replays.items()):
        replay = replay.sort_values("snapshot_index")
        bearing = get_bearing(bearing_id)
        x = replay["snapshot_index"].to_numpy()
        levels = replay["risk_level"].to_numpy()
        for level, color in RISK_COLORS.items():
            # 每段连续同一风险等级的快照涂一块，边界取相邻快照的中点
            inside = np.concatenate([[False], levels == level, [False]])
            edges = np.flatnonzero(inside[1:] != inside[:-1])
            for i, (lo, hi) in enumerate(zip(edges[::2], edges[1::2])):
                ax.axvspan(x[lo] - 0.5, x[hi - 1] + 0.5, color=color, alpha=0.12, lw=0,
                           label=f"风险{RISK_LEVEL_ZH[level]}" if i == 0 else None)
        ax.plot(x, replay["anomaly_score"], color="tab:blue", lw=1.2, label="异常分数")
        ax.axhline(replay["anomaly_threshold"].iloc[0], color="tab:blue", ls="--", lw=1, label="阈值")
        is_triggered = replay["triggered"].astype(bool)
        triggers = replay[is_triggered & ~is_triggered.shift(fill_value=False)]  # 每次触发（复位后可能再次触发）
        name = f"{bearing_id}（{FAILURE_LOCATION_ZH[bearing.failure_location]}，{bearing.lifetime_min} min）"
        for i, (trigger, start) in enumerate(zip(triggers["snapshot_index"], triggers["anomaly_start_index"])):
            ax.axvline(int(start), color="black", ls=":", lw=1, label="异常起始" if i == 0 else None)
            ax.axvline(int(trigger), color="black", lw=1.2, label="触发预测" if i == 0 else None)
        if len(triggers):
            first = int(triggers["snapshot_index"].iloc[0])
            n_resets = int((~is_triggered & is_triggered.shift(fill_value=False)).sum())
            name += f"\n第 {first} 个快照触发（{first / bearing.lifetime_min:.0%}）"
            name += f"，复位 {n_resets} 次" if n_resets else ""
        else:
            name += "\n未触发"
        ax.set(title=name, xlabel="快照序号（已运行分钟）", ylabel="异常分数", xlim=(1, bearing.lifetime_min))
        ax.grid(alpha=0.3)
        if change in replay:
            twin = ax.twinx()
            twin.plot(x, replay[change], color="gray", lw=0.9, alpha=0.8, label="水平 RMS / 健康基线")
            twin.set_yscale("log")
            twin.set_ylabel("水平 RMS 倍数", color="gray")
    spare = list(axes.flat)[len(replays):]
    for ax in spare:
        ax.axis("off")
    handles, labels = [], []
    for a in fig.axes:
        for h, label in zip(*a.get_legend_handles_labels()):
            if label not in labels:
                handles.append(h)
                labels.append(label)
    if spare:
        spare[0].legend(handles, labels, loc="center", fontsize=9)
    else:
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def write_outputs(out_dir: Path, n_consecutive: int, split: str) -> pd.DataFrame:
    """由目录中全部 replay_<轴承>.csv 重新生成 summary.csv 与 anomaly_scores.png，返回汇总表。"""
    replays = {path.stem.removeprefix("replay_"): pd.read_csv(path) for path in sorted(out_dir.glob("replay_*.csv"))}
    summary = pd.DataFrame([summarize_replay(r, n_consecutive) for r in replays.values()])
    summary.to_csv(out_dir / "summary.csv", index=False)
    fig = plot_anomaly_scores(replays, f"诊断服务回放：异常分数与触发点（{split}）")
    fig.savefig(out_dir / "anomaly_scores.png", dpi=150)
    plt.close(fig)
    return summary


# ---------- 命令行 ----------


def main(argv: list[str] | None = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    common.add_argument("--split", choices=sorted(SPLIT_SCHEMES), help="划分方案，覆盖配置中的 split")
    parser = argparse.ArgumentParser(prog="python -m idam.bearing.diagnosis", description="轴承诊断服务：拟合异常检测模型、回放测试轴承")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fit", parents=[common], help="用训练轴承前 10%% 的快照拟合 Isolation Forest")
    replay = commands.add_parser("replay", parents=[common], help="按时间顺序回放测试轴承并打印每步的诊断报告摘要")
    replay.add_argument("bearings", nargs="*", help="要回放的轴承，默认为划分方案的全部测试轴承")
    replay.add_argument("--every", type=int, default=1, help="每隔多少个快照打印一行（触发或复位、风险等级变化时总会打印）")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    scheme = get_split_scheme(args.split or config["split"])
    out_dir = diagnosis_dir(project_path(config["results_dir"]), scheme.name)

    if args.command == "fit":
        try:
            summary = fit_detectors(config, scheme)
        except (FileNotFoundError, ValueError) as e:
            raise SystemExit(f"错误：{e}") from None
        print(f"划分方案 {scheme.name}，{EVALUATION_ZH[summary['evaluation']]}，{len(summary['folds'])} 个模型：")
        for fold in summary["folds"]:
            print(f"  {fold['model_file']}：训练轴承 {', '.join(fold['train_bearings'])}，{fold['n_train']} 个快照，"
                  f"阈值 {fold['threshold']:.4f}（训练分数 {fold['train_score_range'][0]:.4f}~{fold['train_score_range'][1]:.4f}）")
        print(f"已写入 {out_dir / DETECTOR_DIRNAME}")
        return

    service = DiagnosisService.from_config(config, scheme.name)
    bearings = args.bearings or list(scheme.test_bearings)
    for bearing_id in bearings:
        if bearing_id not in scheme.test_bearings:
            print(f"注意：{bearing_id} 不是 {scheme.name} 的测试轴承，分类器、回归器可能用它训练过")
    try:
        for bearing_id in bearings:
            replay_bearing(service, bearing_id, args.every).to_csv(out_dir / f"replay_{bearing_id}.csv", index=False)
    except (FileNotFoundError, KeyError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None
    summary = write_outputs(out_dir, service.settings.n_consecutive, scheme.name)
    columns = ["bearing_id", "trigger_index", "trigger_progress", "pred_location_at_trigger", "true_failure_location",
               "rul_pred_at_trigger", "true_rul_at_trigger", "first_high_index"]
    print(summary[[c for c in columns if c in summary]].round(3).to_string(index=False))
    print(f"已写入 {out_dir}")


if __name__ == "__main__":
    main()
