import streamlit as st
from utils import ui
from utils.data_access import load_scores

ui.setup("CENTRIFUGE AI", "⚙️")
st.markdown("Plateforme de surveillance, détection d'anomalies, Health Index et prévision pour la centrifugeuse **Sulzer CFG-42** "
            "(Arab Potash Company). Utilisez le menu latéral pour naviguer entre les 10 pages.")
st.info("Les résultats sont calculés par `run_pipeline.py` à partir de vos données ; les prévisions et le HI sont des **indicateurs statistiques**, "
        "pas des diagnostics de panne. Aucune défaillance confirmée n'existe dans le dataset.")
if load_scores() is None:
    st.warning("Pipeline non exécuté : lancez `python run_stage1.py` puis `python run_pipeline.py`.")
elif st.button("Ouvrir l'Overview"):
    st.switch_page("pages/1_Overview.py")
