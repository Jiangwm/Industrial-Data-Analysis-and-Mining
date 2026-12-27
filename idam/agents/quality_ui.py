"""质检页（app/pages/2_质检.py）用到的图表与表格，不依赖 Streamlit。输入都是 QualityQueries 的输出（dict）。"""

from idam.neu.metadata import CLASS_NAMES, CLASS_ZH
from idam.neu.quality.cli import CLASS_COLORS, NO_DEFECT_ZH

NO_DEFECT_COLOR = "#bdbdbd"


def machine_defect_figure(summary: dict):
    """各机台按主缺陷的件数（堆叠柱，6 个缺陷类别 + 未检出）。summary 为 machine_summary() 的输出。"""
    import plotly.graph_objects as go

    machines = summary["machines"]
    x = [f"{m['machine_id']} 号机台" for m in machines]
    fig = go.Figure()
    for name in CLASS_NAMES:
        fig.add_trace(go.Bar(x=x, y=[m["main_defect_counts"][name] for m in machines], name=CLASS_ZH[name],
                             marker_color=CLASS_COLORS[name]))
    fig.add_trace(go.Bar(x=x, y=[m["n_pieces"] - m["n_defective_pieces"] for m in machines], name=NO_DEFECT_ZH,
                         marker_color=NO_DEFECT_COLOR))
    for m, label in zip(machines, x):
        fig.add_annotation(x=label, y=m["n_pieces"], text=f"缺陷预警 {m['n_warnings']} 条", showarrow=False,
                           yshift=12, font={"color": "#c44e52", "size": 11})
    fig.update_layout(barmode="stack", height=400, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      yaxis={"title": "件数（按主缺陷）"}, legend={"orientation": "h", "y": -0.15})
    return fig


def trend_figure(trend: dict, highlight: str = "scratches"):
    """某机台按时间分桶的主缺陷构成（堆叠柱），highlight 类别的占比画在右轴。trend 为 machine_trend() 的输出。"""
    import plotly.graph_objects as go

    buckets = trend["buckets"]
    x = [f"{b['start_time'][11:16]}<br>~{b['end_time'][11:16]}" for b in buckets]
    fig = go.Figure()
    for name in CLASS_NAMES:
        fig.add_trace(go.Bar(x=x, y=[b["main_defect_counts"][name] for b in buckets], name=CLASS_ZH[name],
                             marker_color=CLASS_COLORS[name]))
    fig.add_trace(go.Bar(x=x, y=[b["n_without_defect"] for b in buckets], name=NO_DEFECT_ZH, marker_color=NO_DEFECT_COLOR))
    fig.add_trace(go.Scatter(x=x, y=[b["main_defect_share"][highlight] for b in buckets], yaxis="y2",
                             mode="lines+markers", name=f"{CLASS_ZH[highlight]}占比（右轴）",
                             line={"color": "black", "width": 2}))
    fig.update_layout(
        barmode="stack", height=400, margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis={"title": f"时间窗（每桶 {trend['bucket_minutes']:g} 分钟，左开右闭，从该机台最新一件往回分）", "tickangle": 0},
        yaxis={"title": "件数（按主缺陷）"},
        yaxis2={"title": "占比", "overlaying": "y", "side": "right", "range": [0, 1.05], "dtick": 0.2,
                "tickformat": ".0%", "showgrid": False},
        legend={"orientation": "h", "y": -0.35},
    )
    return fig


def warning_rows(warnings: dict) -> list[dict]:
    """recent_warnings() 的输出 → 表格行（中文列名）。"""
    return [{
        "触发时间": w["triggered_at"], "机台": w["machine_id"], "缺陷类别": w["defect_class_zh"],
        "连续件数": w["streak_length"], "件号": f"{w['first_piece_id']}~{w['last_piece_id']}",
        "仍在继续": "是" if w["ongoing"] else "否", "关联工艺原因摘要": w["cause_summary"] or "（无）",
    } for w in warnings["warnings"]]
