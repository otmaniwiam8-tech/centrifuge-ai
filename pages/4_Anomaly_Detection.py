import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils import ui
from utils.config import SENSORS, THEME
from utils.data_access import load_events, load_metrics, require_pipeline
from utils.visualization import downsample, style

ui.setup("Anomaly Detection", "🚨")
sc = require_pipeline()
exp = load_metrics("experiments.json")
a, b = st.slider("Filtre temporel", sc.index.min().to_pydatetime(), sc.index.max().to_pydatetime(), (sc.index.min().to_pydatetime(), sc.index.max().to_pydatetime()))
d = sc.loc[a:b]
t1, t2, t3, t4 = st.tabs(["Isolation Forest", "LSTM Autoencoder", "Détection combinée", "Événements"])
with t1:
    c = st.columns(3)
    n = int(d["if_anomaly"].sum())
    ui.kpi(c[0], "Minutes anormales", f"{n:,}")
    ui.kpi(c[1], "Taux (minutes scorées)", f"{d['if_anomaly'].sum() / max(d['if_score'].notna().sum(), 1) * 100:.2f} %")
    ui.kpi(c[2], "Seuil de score", f"{exp['isolation_forest']['optimise']['test']['seuil']:.3f}" if exp else "n/d")
    sensor = st.selectbox("Capteur à superposer", SENSORS)
    x = d[d["if_score"].notna()]
    xs = x.iloc[:: max(1, len(x) // 4000)]
    fig = go.Figure(go.Scattergl(x=xs.index, y=xs[sensor], mode="lines", line=dict(width=1, color=THEME["primary"]), name=sensor))
    an = x[x["if_anomaly"] == 1]
    an = an.iloc[:: max(1, len(an) // 2000)]
    fig.add_trace(go.Scattergl(x=an.index, y=an[sensor], mode="markers", marker=dict(color=THEME["critical"], size=4), name="anomalie"))
    st.plotly_chart(style(fig, 360), use_container_width=True)
    st.plotly_chart(style(px.histogram(x["if_score"], nbins=100, labels={"value": "score d'anomalie"}), 280, "Distribution des scores"), use_container_width=True)
with t2:
    if "lstm_error" in d.columns and d["lstm_error"].notna().any():
        xs = d[d["lstm_error"].notna()]
        xs = xs.iloc[:: max(1, len(xs) // 4000)]
        st.plotly_chart(style(px.line(xs, y="lstm_error", title="Erreur de reconstruction"), 340), use_container_width=True)
    else:
        st.info("LSTM Autoencoder non exécuté dans cet environnement (TensorFlow requis). Installez TensorFlow puis lancez `python run_pipeline.py --lstm`.")
with t3:
    st.dataframe(d["combined"].value_counts().rename("minutes").to_frame(), use_container_width=True)
    st.caption("both = détectées par les deux modèles ; if_only / lstm_only = un seul modèle ; none = aucune.")
with t4:
    ev = load_events()
    ev = ev[(ev["debut"] >= a) & (ev["fin"] <= b)]
    st.dataframe(ev, use_container_width=True, height=420)
