"""诊断页（app/pages/1_诊断.py）用到的图表，不依赖 Streamlit。"""

import pandas as pd

from idam.agents.diagnosis_payload import trigger_events


def anomaly_curve_figure(curve: pd.DataFrame, lifetime: int, title: str = ""):
    """异常分数曲线（plotly）：分数、阈值、异常快照、处于触发状态的区间，以及触发与复位的快照。

    curve 为 DiagnosisService.anomaly_curve 的结果；横轴固定为 1 ~ lifetime，回放时曲线从左向右延伸。
    """
    import plotly.graph_objects as go

    x = curve["snapshot_index"]
    threshold = float(curve["anomaly_threshold"].iloc[0])
    flags = curve["is_anomalous"].astype(bool)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=curve["anomaly_score"], mode="lines", name="异常分数", line={"color": "#1f77b4"}))
    fig.add_trace(go.Scatter(
        x=x[flags], y=curve.loc[flags, "anomaly_score"], mode="markers", name="异常快照",
        marker={"color": "#d62728", "size": 6},
    ))
    fig.add_hline(y=threshold, line={"dash": "dash", "color": "#1f77b4", "width": 1},
                  annotation_text=f"阈值 {threshold:.4f}", annotation_position="top left")

    triggered = curve["triggered"].astype(bool).to_numpy()
    start = None
    for i, flag in enumerate([*triggered, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            fig.add_vrect(x0=x.iloc[start] - 0.5, x1=x.iloc[i - 1] + 0.5, fillcolor="#ff7f0e", opacity=0.12, line_width=0)
            start = None
    triggers, resets = trigger_events(curve)
    for k in triggers:
        fig.add_vline(x=k, line={"color": "black", "width": 1.5},
                      annotation_text=f"触发（第 {k} 个）", annotation_position="top right")
    for k in resets:
        fig.add_vline(x=k, line={"color": "gray", "dash": "dot", "width": 1},
                      annotation_text=f"复位（第 {k} 个）", annotation_position="bottom right")
    fig.update_layout(
        title=title, height=340, margin={"l": 10, "r": 10, "t": 40 if title else 10, "b": 10},
        xaxis={"title": "快照序号（已运行分钟）", "range": [0.5, lifetime + 0.5]},
        yaxis={"title": "异常分数"}, legend={"orientation": "h", "y": -0.25},
    )
    return fig
