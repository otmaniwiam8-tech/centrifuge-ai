import streamlit as st
from digital_twin.simulation import sensor_status
from utils import ui
from utils.config import ALARMS, LABELS, SENSORS, UNITS
from utils.data_access import require_pipeline
from utils.visualization import sensor_fig

ui.setup("Sensor Monitoring", "📡")
sc = require_pipeline()
a, b = st.slider("Période", sc.index.min().to_pydatetime(), sc.index.max().to_pydatetime(), (sc.index.min().to_pydatetime(), sc.index.max().to_pydatetime()))
d = sc.loc[a:b]
tabs = st.tabs([LABELS[s] for s in SENSORS])
for t, s in zip(tabs, SENSORS):
    with t:
        last = d[s].dropna()
        v = float(last.iloc[-1]) if len(last) else float("nan")
        stt = "unknown" if s == "Temp_Liquid" and d["Temp_Liquid_zero"].iloc[-1] else sensor_status(s, v)
        c = st.columns(6)
        ui.kpi(c[0], "Dernière valeur", f"{v:.1f}", UNITS[s], ui.STATUS_COL[stt])
        for col, (lab, val) in zip(c[1:], [("Moyenne", d[s].mean()), ("Min", d[s].min()), ("Max", d[s].max()), ("Écart-type", d[s].std())]):
            ui.kpi(col, lab, f"{val:.1f}")
        ui.kpi(c[5], f"≥ seuil {ALARMS[s]:g}", f"{int((d[s] >= ALARMS[s]).sum()):,}", "minutes")
        st.markdown(f"État : {ui.badge(ui.STATUS_LAB[stt], stt)} — seuil d'alarme DCS = référence documentée, pas une preuve de panne.", unsafe_allow_html=True)
        st.plotly_chart(sensor_fig(d, s), use_container_width=True)
