"""质检服务命令行：用 YOLO 跑一遍模拟产线并写入数据库，汇总各机台统计与缺陷预警。

用法（在项目根目录）：
    conda run -n agents python -m idam.neu.quality run            # 从已处理的件之后续跑（数据库为空时从头开始）
    conda run -n agents python -m idam.neu.quality run --reset    # 清空数据库后从头跑
    conda run -n agents python -m idam.neu.quality summary        # 只读打开数据库，打印并重新写出汇总

设置在 configs/neu.toml 的 [quality]（产线、注入、缺陷预警的连续件数、每批件数、数据库路径），检测器的阈值取 [detector]，
权重为 <results_dir>/det/<[detector] name>/weights/best.pt。配置有 [rag] 且已建立工艺文件索引（python -m idam.neu.rag build）时，
run 发出的每条缺陷预警附带关联工艺原因摘要（ProcessDocIndex.cause_lookup）；没有索引时摘要为空并打印提示。
run 结束后与 summary 一样写出汇总，与数据库放在同一目录
（默认 results/neu/quality/）：
    quality.db                  SQLite 数据库（检测记录、缺陷预警）
    pieces.csv                  每件一行：机台、件序号、时间、图片编号、图片所属缺陷类别（true_class）、前/后半段、
                                检出的主缺陷与置信度、检出框数、检出的缺陷类别
    machine_counts.csv          各机台 × 缺陷类别（另有“未检出”一行）：作为主缺陷的件数、含该类缺陷的件数、检出框数、
                                图片所属该类别的件数
    injection_share.csv         各机台前、后半段中注入类别（默认划痕）的占比：按图片所属类别、按检出的主缺陷、按“含该类缺陷”
    warnings.csv                全部缺陷预警
    summary.json                以上内容与设置、检出与图片类别的一致率，以及各机台按时间分桶的趋势（machine_trend 的全部桶）
    quality_line_summary.png    看板图：各机台前、后半段检出主缺陷的构成，以及注入类别占比的趋势（与 machine_trend 同一分桶）
图片所属缺陷类别来自排产（文件名），只用于评估，不在数据库中。
"""

import argparse
from collections.abc import Mapping
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd

from idam.config import load_config, project_path, project_relative
from idam.neu.detector import Detector
from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.quality.line import DEFAULT_INJECTED_CLASS, ProductionLine
from idam.neu.quality.queries import MAX_TREND_BUCKETS, MAX_WARNING_LIMIT, NO_DEFECT, QualityQueries
from idam.neu.quality.service import DEFAULT_CONFIG, QualityService, QualitySettings
from idam.plotting import use_chinese_font

NO_DEFECT_ZH = "未检出"
HALF_ZH = {"first": "前半段", "second": "后半段"}
CLASS_COLORS = dict(zip(CLASS_NAMES, ["#4c72b0", "#dd8452", "#55a868", "#8172b3", "#937860", "#c44e52"]))


# ---------- 汇总 ----------


def piece_table(queries: QualityQueries, line: ProductionLine) -> pd.DataFrame:
    """数据库中每件的主缺陷 + 排产中的图片所属类别与前/后半段。数据库中的件与排产不一致时报 ValueError。"""
    detected = pd.DataFrame(queries.pieces())
    schedule = line.schedule_table()
    if detected.empty:
        raise ValueError("数据库中没有检测记录，请先运行 python -m idam.neu.quality run")
    merged = detected.merge(schedule[["piece_id", "machine_id", "machine_seq", "image_id", "true_class", "half"]],
                            on="piece_id", how="left", suffixes=("", "_schedule"))
    mismatch = merged[(merged["image_id"] != merged["image_id_schedule"])
                      | (merged["machine_id"] != merged["machine_id_schedule"])
                      | (merged["machine_seq"] != merged["machine_seq_schedule"])]
    if len(mismatch):
        raise ValueError(f"数据库中有 {len(mismatch)} 件与当前配置的排产不一致（如件号 {int(mismatch['piece_id'].iloc[0])}），"
                         "请用 run --reset 重跑")
    merged = merged.drop(columns=[c for c in merged if c.endswith("_schedule")])
    merged["defect_classes"] = merged["defect_classes"].map(";".join)
    merged["main_matches_truth"] = merged["main_defect"] == merged["true_class"]
    return merged.sort_values("piece_id").reset_index(drop=True)


def machine_counts(pieces: pd.DataFrame, queries: QualityQueries) -> pd.DataFrame:
    rows = []
    for machine_id, group in pieces.groupby("machine_id"):
        counts = {c["defect_class"]: c for c in queries.defect_counts(machine_id=int(machine_id))["by_class"]}
        for name in CLASS_NAMES:
            rows.append({
                "machine_id": machine_id, "defect_class": name, "defect_class_zh": CLASS_ZH[name],
                "n_main_pieces": int((group["main_defect"] == name).sum()),
                "n_pieces_with_class": counts[name]["n_pieces"], "n_boxes": counts[name]["n_boxes"],
                "n_true_pieces": int((group["true_class"] == name).sum()),
            })
        rows.append({
            "machine_id": machine_id, "defect_class": NO_DEFECT, "defect_class_zh": NO_DEFECT_ZH,
            "n_main_pieces": int(group["main_defect"].isna().sum()), "n_pieces_with_class": None, "n_boxes": None,
            "n_true_pieces": None,
        })
    return pd.DataFrame(rows)


def injection_share(pieces: pd.DataFrame, defect_class: str) -> pd.DataFrame:
    """各机台前、后半段中 defect_class 的占比：按图片所属类别、按主缺陷、按含该类缺陷。"""
    rows = []
    for (machine_id, half), group in pieces.groupby(["machine_id", "half"]):
        n = len(group)
        n_true = int((group["true_class"] == defect_class).sum())
        n_main = int((group["main_defect"] == defect_class).sum())
        n_any = int(group["defect_classes"].str.split(";").map(lambda cs: defect_class in cs).sum())
        rows.append({
            "machine_id": machine_id, "half": half, "half_zh": HALF_ZH[half], "defect_class": defect_class,
            "first_piece_seq": int(group["machine_seq"].min()), "last_piece_seq": int(group["machine_seq"].max()),
            "n_pieces": n, "n_true": n_true, "true_share": n_true / n,
            "n_main_detected": n_main, "main_detected_share": n_main / n,
            "n_with_class_detected": n_any, "with_class_detected_share": n_any / n,
        })
    return pd.DataFrame(rows)


def agreement(pieces: pd.DataFrame) -> dict:
    """检出的主缺陷与图片所属缺陷类别的一致率（全部、按图片所属类别），以及各类别未检出缺陷的件数。"""
    per_class = []
    for name in CLASS_NAMES:
        group = pieces[pieces["true_class"] == name]
        per_class.append({
            "true_class": name, "true_class_zh": CLASS_ZH[name], "n_pieces": len(group),
            "main_matches": int(group["main_matches_truth"].sum()),
            "main_match_rate": float(group["main_matches_truth"].mean()) if len(group) else None,
            "n_without_detection": int(group["main_defect"].isna().sum()),
        })
    return {
        "n_pieces": len(pieces), "main_matches": int(pieces["main_matches_truth"].sum()),
        "main_match_rate": float(pieces["main_matches_truth"].mean()),
        "n_without_detection": int(pieces["main_defect"].isna().sum()),
        "per_true_class": per_class,
        "note": "主缺陷为一件中置信度最高的检出框；图片所属缺陷类别取自文件名，只用于评估",
    }


def plot_line_summary(pieces: pd.DataFrame, trends: Mapping[int, dict], warnings: list[dict], defect_class: str,
                      injected_machine: int | None, second_half_from: int, warning_streak: int = 3) -> Figure:
    """左：各机台前、后半段检出主缺陷的构成（堆叠柱）；右：defect_class 作为主缺陷的占比，取各机台 machine_trend 的
    全部桶（trends：机台编号 → machine_trend 的输出），点画在桶内件序号的中间；注入机台另画图片所属类别的占比，
    ▼ 为该类别缺陷预警的触发件。"""
    use_chinese_font()
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.15, 1]})
    machines = sorted(pieces["machine_id"].unique())
    n_warn = pd.Series([w["machine_id"] for w in warnings]).value_counts().to_dict() if warnings else {}
    width = 0.38
    for i, machine_id in enumerate(machines):
        for offset, half in ((-width / 2 - 0.01, "first"), (width / 2 + 0.01, "second")):
            group = pieces[(pieces["machine_id"] == machine_id) & (pieces["half"] == half)]
            bottom = 0
            for name in [*CLASS_NAMES, None]:
                n = int(group["main_defect"].isna().sum()) if name is None else int((group["main_defect"] == name).sum())
                left.bar(i + offset, n, width, bottom=bottom, color="#d9d9d9" if name is None else CLASS_COLORS[name],
                         edgecolor="white", lw=0.5,
                         label=(NO_DEFECT_ZH if name is None else CLASS_ZH[name]) if i == 0 and half == "first" else None)
                if n >= 3:
                    left.text(i + offset, bottom + n / 2, str(n), ha="center", va="center", fontsize=7,
                              color="black" if name is None else "white")
                bottom += n
            left.text(i + offset, bottom + 0.6, HALF_ZH[half], ha="center", va="bottom", fontsize=7)
        top = pieces[pieces["machine_id"] == machine_id].groupby("half").size().max()
        left.text(i, top + 2.5, f"缺陷预警 {n_warn.get(machine_id, 0)} 条", ha="center", fontsize=8, color="tab:red")
    left.set_xticks(range(len(machines)), [f"{m} 号机台" for m in machines])
    left.set_ylabel("件数（按检出的主缺陷）")
    left.set_ylim(0, pieces.groupby(["machine_id", "half"]).size().max() + 5)
    left.set_title(f"各机台前、后半段的检出主缺陷构成（后半段从第 {second_half_from} 件起）")
    left.legend(ncol=7, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)

    zh = CLASS_ZH[defect_class]
    for machine_id in machines:
        buckets = [b for b in trends[machine_id]["buckets"] if b["n_pieces"]]
        centers = [(b["first_piece_seq"] + b["last_piece_seq"]) / 2 for b in buckets]
        highlight = machine_id == injected_machine
        right.plot(centers, [b["main_defect_share"][defect_class] for b in buckets], marker="o",
                   ms=4 if highlight else 3, lw=2.2 if highlight else 1, color="tab:red" if highlight else None,
                   alpha=1 if highlight else 0.7, label=f"{machine_id} 号机台（检出）")
        if highlight:
            group = pieces[pieces["machine_id"] == machine_id]
            truth = [((group["machine_seq"].between(b["first_piece_seq"], b["last_piece_seq"]))
                      & (group["true_class"] == defect_class)).sum() / b["n_pieces"] for b in buckets]
            right.plot(centers, truth, ls="--", color="tab:red", lw=1.2, alpha=0.8,
                       label=f"{machine_id} 号机台（图片所属类别）")
    right.axvline(second_half_from - 0.5, color="gray", ls=":", lw=1)
    right.text(second_half_from, 1.0, " 后半段", color="gray", fontsize=8, va="top")
    seq = pieces.set_index("piece_id")["machine_seq"]
    marked = False
    for w in warnings:
        if w["defect_class"] == defect_class:   # 触发件为连续段的第 warning_streak 件
            right.plot(seq[w["first_piece_id"]] + warning_streak - 1, 1.04, marker="v", ms=7, ls="none",
                       color="tab:red" if w["machine_id"] == injected_machine else "gray",
                       label=f"{zh}缺陷预警的触发件（红：{injected_machine} 号机台，灰：其他机台）" if not marked else None)
            marked = True
    minutes = trends[machines[0]]["bucket_minutes"]
    right.set(xlabel=f"机台件序号（每 {minutes:g} 分钟一桶，从各机台最新一件往回分，点在桶内件序号的中间）",
              ylabel=f"{zh}作为主缺陷的占比", ylim=(-0.03, 1.1), title=f"{zh}占比的趋势（machine_trend）")
    right.grid(alpha=0.3)
    right.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout()
    return fig


def write_summary(config: dict, db: Path, line: ProductionLine | None = None) -> dict:
    """只读打开 db，写出汇总文件（见模块说明）到 db 所在目录，返回 summary.json 的内容。"""
    settings = QualitySettings.from_config(config.get("quality", {}))
    line = line or ProductionLine.from_config(config)
    out_dir = db.parent
    queries = QualityQueries.from_path(db, settings.warning_streak, settings.trend_bucket_minutes)
    try:
        pieces = piece_table(queries, line)
        warnings = queries.recent_warnings(limit=MAX_WARNING_LIMIT)
        machines = queries.machine_summary()
        totals = queries.defect_counts()
        counts = machine_counts(pieces, queries)
        trends = {m["machine_id"]: queries.machine_trend(m["machine_id"], last_buckets=MAX_TREND_BUCKETS)
                  for m in machines["machines"]}
    finally:
        queries.close()
    injection = settings.line.injection
    defect_class = injection.defect_class if injection is not None else DEFAULT_INJECTED_CLASS
    shares = injection_share(pieces, defect_class)

    pieces.to_csv(out_dir / "pieces.csv", index=False)
    counts.to_csv(out_dir / "machine_counts.csv", index=False)
    shares.to_csv(out_dir / "injection_share.csv", index=False)
    pd.DataFrame(warnings["warnings"]).to_csv(out_dir / "warnings.csv", index=False)
    fig = plot_line_summary(pieces, trends, warnings["warnings"], defect_class,
                            injection.machine_id if injection is not None else None, line.second_half_from,
                            settings.warning_streak)
    fig.savefig(out_dir / "quality_line_summary.png", dpi=150)
    plt.close(fig)

    summary = {
        "db": project_relative(db),
        "settings": {"line": settings.line.to_dict(), "warning_streak": settings.warning_streak,
                     "batch_size": settings.batch_size, "trend_bucket_minutes": settings.trend_bucket_minutes,
                     "detector": {k: config["detector"][k] for k in ("name", "conf", "iou", "imgsz")}},
        "n_scheduled": line.total, "n_processed": len(pieces), "second_half_from_piece_seq": line.second_half_from,
        "defect_counts": totals,
        "machines": machines["machines"],
        "warnings": warnings["warnings"], "n_warnings": warnings["total"],
        "injection_share": shares.to_dict(orient="records"),
        "machine_trends": list(trends.values()),
        "agreement": agreement(pieces),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def print_summary(summary: dict) -> None:
    rows = []
    for m in summary["machines"]:
        row = {"机台": m["machine_id"], "件数": m["n_pieces"]}
        row |= {CLASS_ZH[name]: n for name, n in m["main_defect_counts"].items()}
        row |= {NO_DEFECT_ZH: m["n_pieces"] - m["n_defective_pieces"], "缺陷预警": m["n_warnings"]}
        rows.append(row)
    print("各机台检出主缺陷的件数：")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"缺陷预警 {summary['n_warnings']} 条：")
    for w in summary["warnings"][::-1]:
        print(f"  {w['triggered_at']}  {w['machine_id']} 号机台  {w['defect_class_zh']}  连续 {w['streak_length']} 件"
              f"（件号 {w['first_piece_id']}~{w['last_piece_id']}）")
    print("注入类别的占比（图片所属类别 / 检出主缺陷）：")
    for s in summary["injection_share"]:
        print(f"  {s['machine_id']} 号机台{s['half_zh']}（第 {s['first_piece_seq']}~{s['last_piece_seq']} 件，{s['n_pieces']} 件）："
              f"{s['true_share']:.1%} / {s['main_detected_share']:.1%}")
    a = summary["agreement"]
    print(f"检出主缺陷与图片所属类别一致 {a['main_matches']}/{a['n_pieces']}（{a['main_match_rate']:.1%}），"
          f"未检出缺陷 {a['n_without_detection']} 件")


# ---------- 命令行 ----------


def yolo_detector(config: dict, device: str) -> Detector:
    """按 [detector] 加载训练好的 YOLO 检测器。"""
    from idam.neu.detector import YoloDetector
    from idam.neu.train_detector import run_dir, ultralytics_device
    from idam.training import resolve_device

    weights = run_dir(config) / "weights" / "best.pt"
    return YoloDetector.from_config(weights, config["detector"], device=ultralytics_device(resolve_device(device)))


def process_cause_lookup(config: dict):
    """配置有 [rag] 且工艺文件索引已建立时，返回缺陷预警的 cause_lookup（工艺文件索引的 cause_lookup），否则 None。
    第二个返回值为给用户的说明（索引不存在时提示先 build）。"""
    if "rag" not in config:
        return None, None
    from idam.neu.rag import ProcessDocIndex

    index = ProcessDocIndex.from_config(config)
    if not index.exists:
        return None, ("未找到工艺文件索引，本次发出的缺陷预警不附带关联工艺原因摘要；"
                      "请先运行 python -m idam.neu.rag build")
    return index.cause_lookup, "缺陷预警的关联工艺原因摘要取自工艺文件索引"


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"应为正整数，实际为 {value}")
    return value


def main(argv: list[str] | None = None, detector: Detector | None = None) -> dict:
    """detector 只供测试注入桩检测器；不给出时 run 加载 YOLO。返回 summary.json 的内容。"""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=DEFAULT_CONFIG, help=f"配置文件（默认 {DEFAULT_CONFIG}）")
    common.add_argument("--db", help="数据库路径，默认取 [quality] 的 db_path")
    parser = argparse.ArgumentParser(prog="python -m idam.neu.quality", description="质检服务：模拟产线检测与汇总")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", parents=[common], help="用 YOLO 跑一遍模拟产线，写入检测记录与缺陷预警")
    run.add_argument("--reset", action="store_true", help="先清空数据库，从第 1 件开始")
    run.add_argument("--batch-size", type=_positive_int, help="每批件数，默认取 [quality] 的 batch_size")
    run.add_argument("--device", default="cuda", help="推理设备，默认 cuda；没有 GPU 时须显式指定 --device cpu")
    commands.add_parser("summary", parents=[common], help="只读打开数据库，打印各机台统计与缺陷预警并写出汇总")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    db = project_path(args.db or QualitySettings.from_config(config.get("quality", {})).db_path)
    try:
        if args.command == "run":
            cause_lookup, note = process_cause_lookup(config)
            if note:
                print(note)
            with QualityService.from_config(config, detector or yolo_detector(config, args.device), db=db,
                                            reset=args.reset, cause_lookup=cause_lookup) as service:
                line = service.line
                start = line.position
                print(f"{line.total} 件，{line.n_machines} 个机台；"
                      + (f"从第 {start + 1} 件续跑" if start else "从第 1 件开始") + f"，数据库 {db}")
                while not line.done:
                    result = service.process_next_batch(args.batch_size)
                    for w in result.new_warnings:
                        print(f"  缺陷预警：{w.triggered_at:%H:%M:%S} {w.machine_id} 号机台 {CLASS_ZH[w.defect_class]}"
                              f"（件号 {w.first_piece_id}~{w.last_piece_id}）")
                print(f"已处理 {service.processed_count()} 件")
            summary = write_summary(config, db, line)
        else:
            summary = write_summary(config, db)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"错误：{e}") from None
    print_summary(summary)
    print(f"已写入 {db.parent}")
    return summary


if __name__ == "__main__":
    main()
