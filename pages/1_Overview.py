import plotly.express as px
import streamlit as st
from digital_twin.simulation import component_states, global_status, sensor_status
from utils import ui
from utils.config import SENSORS, UNITS, LABELS, THEME
from utils.data_access import load_events, load_metrics, require_pipeline
from utils.visualization import hi_fig, style

sc = require_pipeline()
run = sc[sc["model_mask"]]
last = run.iloc[-1]
hi = float(last["HI"]) if last["HI"] == last["HI"] else None
vals = {c: float(sc[c].dropna().iloc[-1]) for c in SENSORS}
status = global_status(hi, component_states(vals, hi))
ui.setup("Overview Dashboard", "📊", status)
ev = load_events()
risk = {"ok": "Faible", "watch": "Modéré", "critical": "Élevé"}[status]
c = st.columns(4)
ui.kpi(c[0], "Health Index (dernière mesure en marche)", f"{hi:.0f} / 100" if hi is not None else "n/d", str(run.index[-1]), ui.STATUS_COL[status])
ui.kpi(c[1], "Événements d'anomalie (IF)", f"{len(ev)}", f"{int(sc['if_anomaly'].sum())} minutes")
ui.kpi(c[2], "Niveau de risque (indicatif)", risk, "règle HI + seuils", ui.STATUS_COL[status])
ui.kpi(c[3], "Statut global", ui.STATUS_LAB[status], "", ui.STATUS_COL[status])
st.markdown("#### Dernières valeurs disponibles")
cols = st.columns(4)
for col, s in zip(cols, SENSORS):
    stt = sensor_status(s, vals[s])
    ui.kpi(col, LABELS[s], f"{vals[s]:.1f}", UNITS[s], ui.STATUS_COL[stt])
st.markdown("#### Évolution du Health Index")
st.plotly_chart(hi_fig(sc["HI"].dropna()), use_container_width=True)
l, r = st.columns(2)
with l:
    st.markdown("#### Répartition des anomalies")
    if len(ev):
        fig = px.pie(ev, names="capteur_dominant", hole=0.5, color_discrete_sequence=[THEME["primary"], THEME["teal"], THEME["warning"], THEME["critical"]])
        st.plotly_chart(style(fig, 330), use_container_width=True)
with r:
    st.markdown("#### Historique des alertes (top par score)")
    st.dataframe(ev.head(12)[["debut", "duree_min", "score_max", "capteur_dominant", "HI_min"]] if len(ev) else ev, use_container_width=True, height=330)
