"""实训报告的一致性检查：图片引用、未引用的图与图表编号。"""

from pathlib import Path

from idam.config import PROJECT_ROOT
from idam.report_check import Label, check_report, main


def write_report(tmp_path: Path, text: str, figures: tuple[str, ...] = ()) -> Path:
    report = tmp_path / "report" / "报告.md"
    (report.parent / "figures").mkdir(parents=True)
    for name in figures:
        path = report.parent / "figures" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x89PNG")
    report.write_text(text, encoding="utf-8")
    return report


def test_clean_report_passes(tmp_path):
    report = write_report(tmp_path, (
        "【图 1-1】示意\n\n![a](figures/a/one.png)\n\n【表 1-1】统计\n\n【表 1-1a】补充\n\n见图 1-1 与表 1-1a。\n"
    ), figures=("a/one.png",))

    result = check_report(report)

    assert result.ok
    assert result.images == ["figures/a/one.png"]
    assert result.labels == [Label("图", 1, 1), Label("表", 1, 1), Label("表", 1, 1, "a")]
    assert main([str(report)]) == 0


def test_missing_unreferenced_and_outside_images(tmp_path):
    report = write_report(tmp_path, (
        "![存在](figures/one.png)\n![缺失](figures/missing.png)\n![目录外](../outside.png)\n"
        "写作说明中的示例 `![](figures/example.png)` 不算引用。\n"
        "```\n![](figures/in_code.png)\n```\n"
    ), figures=("one.png", "unused.jpg", "sub/unused.png", "notes.txt"))
    (tmp_path / "outside.png").write_bytes(b"\x89PNG")

    result = check_report(report)

    assert not result.ok
    assert result.images == ["figures/one.png", "figures/missing.png", "../outside.png"]
    assert result.missing_images == ["figures/missing.png"]
    assert result.outside_figures == ["../outside.png"]
    assert result.unreferenced_figures == ["sub/unused.png", "unused.jpg"]  # 非图片文件不算
    assert main([str(report)]) == 1


def test_duplicate_gap_order_and_dangling_labels(tmp_path):
    report = write_report(tmp_path, (
        "【图 2-1】一\n【图 2-1】重复\n【图 2-3】跳过了 2-2\n"
        "【表 2-2】先出现\n【表 2-1】后出现\n【表 2-1c】缺 a、b\n"
        "【表 3-1】另一章从 1 起\n"
        "正文引用表 2-2、图 2-3 与不存在的表 5-1、图 2-1b；`表 9-9` 在代码中不算。\n"
    ))

    result = check_report(report)

    assert result.duplicate_labels == [Label("图", 2, 1)]
    assert result.numbering_gaps == ["图 2-2 缺号（同章已有 图 2-3）", "表 2-1 的字母后缀缺少 表 2-1a、表 2-1b"]
    assert result.out_of_order == ["表 2-1 出现在 表 2-2 之后", "表 2-1c 出现在 表 2-2 之后"]
    assert result.dangling_references == ["表 5-1", "图 2-1b"]
    assert not result.ok


def test_project_report_is_consistent():
    """docs/report/实训报告.md 引用的图都在 figures/ 下，figures/ 中的图都被引用，编号没有重复、缺号或悬空引用。"""
    result = check_report(PROJECT_ROOT / "docs" / "report" / "实训报告.md")

    assert result.missing_images == []
    assert result.outside_figures == []
    assert result.unreferenced_figures == []
    assert result.duplicate_labels == []
    assert result.numbering_gaps == []
    assert result.out_of_order == []
    assert result.dangling_references == []


def test_default_report_resolved_from_project_root(tmp_path, monkeypatch, capsys):
    """不带参数时检查项目的报告，与当前目录无关。"""
    monkeypatch.chdir(tmp_path)

    assert main([]) == 0
    assert "图片文件不存在：无" in capsys.readouterr().out
