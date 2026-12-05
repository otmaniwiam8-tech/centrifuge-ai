import pandas as pd
import plotly.graph_objects as go
from utils.config import ALARMS, HEALTH_ZONES, LABELS, THEME, UNITS


def style(fig, height=380, title=None):
    fig.update_layout(template="plotly_dark", paper_bgcolor=THEME["card"], plot_bgcolor=THEME["card"], height=height,
                      margin=dict(l=40, r=20, t=40 if title else 20, b=30), title=title, font=dict(color=THEME["text"]),
                      legend=dict(orientation="h", y=1.08))
    return fig


def downsample(df: pd.DataFrame, max_points=3000) -> pd.DataFrame:
    """Agrégation visuelle uniquement (les modèles utilisent les données complètes)."""
    if len(df) <= max_points:
        return df
    span = (df.index[-1] - df.index[0]).total_seconds()
    rule = f"{max(1, int(span / max_points))}s"
    num = df.select_dtypes("number")
    return num.resample(rule).mean().dropna(how="all")


def sensor_fig(df, sensor, show_alarm=True, height=320):
    d = downsample(df[[sensor]])
    fig = go.Figure(go.Scattergl(x=d.index, y=d[sensor], mode="lines", line=dict(color=THEME["primary"], width=1), name=LABELS[sensor]))
    if show_alarm:
        fig.add_hline(y=ALARMS[sensor], line=dict(color=THEME["critical"], dash="dash"), annotation_text="seuil alarme DCS")
    fig.update_yaxes(title=UNITS[sensor])
    return style(fig, height)


def hi_fig(hi: pd.Series, height=380):
    d = downsample(hi.to_frame("HI"))
    fig = go.Figure()
    for lo, hi_, name, col in HEALTH_ZONES:
        fig.add_hrect(y0=lo, y1=hi_, fillcolor=col, opacity=0.08, line_width=0, annotation_text=name, annotation_position="right")
    fig.add_trace(go.Scattergl(x=d.index, y=d["HI"], mode="lines", line=dict(color=THEME["teal"], width=1.2), name="HI"))
    fig.update_yaxes(range=[0, 100], title="Health Index")
    return style(fig, height)
