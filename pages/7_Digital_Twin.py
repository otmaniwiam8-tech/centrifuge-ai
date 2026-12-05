import streamlit as st
import streamlit.components.v1 as components
from digital_twin.simulation import SCENARIOS, baseline_values, component_states, global_status, simulate
from digital_twin.viewer import build_html
from models.pca_health_index import PCAHealthIndex
from utils import ui
from utils.config import SENSORS, UNITS
from utils.data_access import require_pipeline

ui.setup("Digital Twin 3D", "🧊")
sc = require_pipeline()
hm = PCAHealthIndex.load()
t1, t2 = st.tabs(["Valeurs observées", "Simulation numérique"])
with t1:
    ts = st.select_slider("Instant (observations en marche)", options=list(sc[sc["model_mask"]].index[:: 720]), value=list(sc[sc["model_mask"]].index[:: 720])[-1])
    row = sc.loc[ts]
    vals = {c: float(row[c]) for c in SENSORS}
    if bool(row["Temp_Liquid_zero"]):
        vals["Temp_Liquid"] = float("nan")
    hi = float(row["HI"]) if row["HI"] == row["HI"] else None
    comp = component_states(vals, hi)
    components.html(build_html(comp, vals, hi, 520, "Valeurs observées"), height=540)
    st.caption(f"Statut global : {ui.STATUS_LAB[global_status(hi, comp)]}. Modèle procédural simplifié : aucune donnée moteur ni paramètre mécanique n'est supposée.")
with t2:
    st.info("**Simulation numérique** : on perturbe des valeurs de capteurs et on évalue statuts et HI estimé avec le modèle PCA. Ce n'est **pas** une simulation physique de la machine.")
    base = baseline_values(sc)
    name = st.selectbox("Scénario", list(SCENARIOS))
    k = st.slider("Intensité", 0.0, 2.0, 1.0, 0.1)
    cols = st.columns(4)
    ov = {}
    for col, s in zip(cols, SENSORS):
        v = col.number_input(f"{s} ({UNITS[s]}) — forcer", value=None, placeholder="auto", format="%.1f")
        if v is not None:
            ov[s] = v
    res = simulate(hm, base, name, k, ov or None)
    c = st.columns(3)
    ui.kpi(c[0], "HI estimé avant", f"{res['HI_avant']:.0f}")
    ui.kpi(c[1], "HI estimé après", f"{res['HI_apres']:.0f}", "", ui.STATUS_COL[res["statut_global_apres"]])
    ui.kpi(c[2], "Statut global après", ui.STATUS_LAB[res["statut_global_apres"]], "", ui.STATUS_COL[res["statut_global_apres"]])
    components.html(build_html(res["composants_apres"], res["apres"], res["HI_apres"], 480, "SIMULATION numérique"), height=500)
    st.dataframe({"Capteur": SENSORS, "Avant": [round(res["avant"][s], 1) for s in SENSORS], "Après (simulé)": [round(res["apres"][s], 1) for s in SENSORS]}, use_container_width=True)
    st.markdown("**Alertes simulées :** " + ("; ".join(res["alertes"]) if res["alertes"] else "aucune"))
    st.session_state["sim_context"] = {"scenario": name, "intensite": k, "HI_avant": res["HI_avant"], "HI_apres": res["HI_apres"], "alertes": res["alertes"], "nature": res["nature"]}
    st.dataframe({"Composant": list(res["composants_avant"]), "Avant": list(res["composants_avant"].values()), "Après": list(res["composants_apres"].values())}, use_container_width=True)
